"""Core DSP engine: voice cleanup, lookahead sidechain ducking, LUFS normalization & true-peak limiter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from duckmix.filters import (
    apply_biquad,
    highpass_biquad,
    lowpass_biquad,
    oversample_4x_peak_envelope,
    peaking_biquad,
)
from duckmix.io import AudioBuffer, resample_linear
from duckmix.loudness import LoudnessReport, measure_loudness
from duckmix.presets import MixPreset, get_preset

_EPS = 1e-12


@dataclass
class VoiceCleanupConfig:
    """Voice narration cleanup chain configuration."""

    hpf_hz: float = 80.0
    presence_hz: float = 3100.0
    presence_db: float = 2.2
    de_mud_hz: float = 260.0
    de_mud_db: float = -1.4
    comp_threshold_db: float = -18.0
    comp_ratio: float = 3.0
    comp_knee_db: float = 6.0
    comp_attack_ms: float = 12.0
    comp_release_ms: float = 110.0

    @classmethod
    def from_preset(cls, preset: MixPreset) -> VoiceCleanupConfig:
        return cls(
            hpf_hz=preset.voice_hpf_hz,
            presence_hz=preset.voice_presence_hz,
            presence_db=preset.voice_presence_db,
            comp_threshold_db=preset.voice_comp_threshold_db,
            comp_ratio=preset.voice_comp_ratio,
            comp_knee_db=preset.voice_comp_knee_db,
        )


@dataclass
class DuckingConfig:
    """Lookahead sidechain BGM ducking configuration."""

    threshold_db: float = -28.0
    depth_db: float = 13.5
    attack_ms: float = 35.0
    hold_ms: float = 140.0
    release_ms: float = 420.0
    lookahead_ms: float = 30.0
    knee_db: float = 6.0
    bgm_gain_db: float = -7.5

    @classmethod
    def from_preset(cls, preset: MixPreset) -> DuckingConfig:
        return cls(
            threshold_db=preset.duck_threshold_db,
            depth_db=preset.duck_depth_db,
            attack_ms=preset.duck_attack_ms,
            hold_ms=preset.duck_hold_ms,
            release_ms=preset.duck_release_ms,
            lookahead_ms=preset.duck_lookahead_ms,
            knee_db=preset.duck_knee_db,
            bgm_gain_db=preset.bgm_gain_db,
        )


@dataclass
class MixResult:
    """Complete result from mix_and_master, including audio stems and telemetry."""

    master: AudioBuffer
    voice_processed: AudioBuffer
    bgm_before: AudioBuffer
    bgm_ducked: AudioBuffer
    gain_reduction_db: np.ndarray  # control-rate GR curve in dB (<= 0.0)
    gr_times_s: np.ndarray
    loudness_before: LoudnessReport
    loudness_after: LoudnessReport
    target_lufs: float
    true_peak_ceiling_dbtp: float
    preset_name: str
    applied_master_gain_db: float
    max_duck_gr_db: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset_name,
            "target_lufs": round(float(self.target_lufs), 2),
            "true_peak_ceiling_dbtp": round(float(self.true_peak_ceiling_dbtp), 2),
            "applied_master_gain_db": round(float(self.applied_master_gain_db), 2),
            "max_duck_gr_db": round(float(self.max_duck_gr_db), 2),
            "duration_s": round(float(self.master.duration_s), 3),
            "sample_rate": self.master.sample_rate,
            "loudness_before": self.loudness_before.to_dict(),
            "loudness_after": self.loudness_after.to_dict(),
        }


def _sliding_rms_control_rate(
    mono: np.ndarray,
    sample_rate: int,
    control_hz: int = 1000,
    window_ms: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth sliding RMS level in dBFS at control_hz (default 1 kHz)."""
    n = mono.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    win = max(1, int(round(sample_rate * window_ms / 1000.0)))
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(mono * mono, out=csum[1:])

    num_ctrl = max(1, int(math.ceil(n * control_hz / float(sample_rate))))
    ctrl_times = np.arange(num_ctrl, dtype=np.float64) / float(control_hz)
    centers = np.clip(np.round(ctrl_times * sample_rate).astype(np.int64), 0, n - 1)
    half = win // 2
    starts = np.maximum(0, centers - half)
    ends = np.minimum(n, starts + win)
    lengths = np.maximum(1, ends - starts)
    rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / lengths))
    level_db = 20.0 * np.log10(np.maximum(rms, _EPS))
    return ctrl_times, level_db


def _soft_knee_gain_reduction(
    level_db: np.ndarray,
    threshold_db: float,
    ratio: float,
    knee_db: float,
) -> np.ndarray:
    """Compute static soft-knee compressor gain reduction (<= 0 dB)."""
    slope = 1.0 - 1.0 / max(ratio, 1.0)
    over = level_db - threshold_db
    if knee_db <= 1e-6:
        return np.where(over > 0.0, -slope * over, 0.0)
    half_k = knee_db * 0.5
    gr = np.zeros_like(level_db)
    in_knee = (over > -half_k) & (over < half_k)
    above = over >= half_k
    gr[in_knee] = -slope * ((over[in_knee] + half_k) ** 2) / (2.0 * knee_db)
    gr[above] = -slope * over[above]
    return gr


def _smooth_envelope(
    target_gr_db: np.ndarray,
    control_hz: int,
    attack_ms: float,
    hold_ms: float,
    release_ms: float,
) -> np.ndarray:
    """Apply smooth attack, hold, and release ballistics to a <=0 dB gain-reduction target."""
    m = target_gr_db.shape[0]
    if m == 0:
        return target_gr_db.copy()

    dt_ms = 1000.0 / float(control_hz)
    a_coeff = math.exp(-dt_ms / max(attack_ms, 0.5))
    r_coeff = math.exp(-dt_ms / max(release_ms, 1.0))
    hold_steps = max(0, int(round(hold_ms / dt_ms)))

    out = np.empty(m, dtype=np.float64)
    env = 0.0
    hold_left = 0

    for i in range(m):
        tgt = float(target_gr_db[i])
        if tgt < env:
            env = a_coeff * env + (1.0 - a_coeff) * tgt
            hold_left = hold_steps
        elif hold_left > 0:
            hold_left -= 1
            if tgt < env:
                env = a_coeff * env + (1.0 - a_coeff) * tgt
        else:
            env = r_coeff * env + (1.0 - r_coeff) * tgt
        out[i] = env
    return out


def process_voice_chain(
    voice: AudioBuffer,
    config: VoiceCleanupConfig | None = None,
) -> AudioBuffer:
    """Apply broadcast voice cleanup: high-pass rumble filter, presence EQ, soft-knee compressor."""
    cfg = config or VoiceCleanupConfig()
    sr = voice.sample_rate
    x = voice.samples.copy()

    if cfg.hpf_hz > 0.0 and cfg.hpf_hz < sr * 0.45:
        b, a = highpass_biquad(cfg.hpf_hz, sr)
        x = apply_biquad(x, b, a)

    if abs(cfg.de_mud_db) > 1e-4 and cfg.de_mud_hz < sr * 0.45:
        b, a = peaking_biquad(cfg.de_mud_hz, sr, cfg.de_mud_db, q=1.4)
        x = apply_biquad(x, b, a)

    if abs(cfg.presence_db) > 1e-4 and cfg.presence_hz < sr * 0.45:
        b, a = peaking_biquad(cfg.presence_hz, sr, cfg.presence_db, q=1.1)
        x = apply_biquad(x, b, a)

    ctrl_hz = 1000
    mono = np.mean(x, axis=0)
    ctrl_t, lvl_db = _sliding_rms_control_rate(mono, sr, control_hz=ctrl_hz, window_ms=12.0)
    raw_gr = _soft_knee_gain_reduction(lvl_db, cfg.comp_threshold_db, cfg.comp_ratio, cfg.comp_knee_db)
    smooth_gr = _smooth_envelope(
        raw_gr,
        control_hz=ctrl_hz,
        attack_ms=cfg.comp_attack_ms,
        hold_ms=10.0,
        release_ms=cfg.comp_release_ms,
    )

    active_gr = smooth_gr[smooth_gr < -0.5]
    makeup_db = -0.55 * float(np.median(active_gr)) if active_gr.size > 0 else 0.0
    total_gr_db = smooth_gr + makeup_db

    sample_t = np.arange(x.shape[1], dtype=np.float64) / float(sr)
    gain_lin = 10.0 ** (np.interp(sample_t, ctrl_t, total_gr_db) / 20.0)
    return AudioBuffer(x * gain_lin[np.newaxis, :], sr)


def compute_ducking_envelope(
    voice: AudioBuffer,
    config: DuckingConfig | None = None,
    control_hz: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute lookahead sidechain gain-reduction curve (in dB, <= 0.0) from voice sidechain.

    Returns (times_s, gr_db) at control_hz.
    """
    cfg = config or DuckingConfig()
    sr = voice.sample_rate
    mono = voice.to_mono()

    if mono.size > 0:
        b_hp, a_hp = highpass_biquad(min(150.0, sr * 0.4), sr)
        b_lp, a_lp = lowpass_biquad(min(4500.0, sr * 0.45), sr)
        sc = apply_biquad(apply_biquad(mono, b_hp, a_hp), b_lp, a_lp)
    else:
        sc = mono

    ctrl_t, lvl_db = _sliding_rms_control_rate(sc, sr, control_hz=control_hz, window_ms=20.0)
    if ctrl_t.size == 0:
        return ctrl_t, np.zeros(0, dtype=np.float64)

    half_k = max(cfg.knee_db, 1.0) * 0.5
    over = lvl_db - cfg.threshold_db
    norm = np.clip((over + half_k) / (cfg.knee_db + 8.0), 0.0, 1.0)
    amount = norm * norm * (3.0 - 2.0 * norm)
    target_gr_db = -abs(cfg.depth_db) * amount

    la_steps = max(0, int(round(cfg.lookahead_ms * control_hz / 1000.0)))
    if la_steps > 0 and la_steps < target_gr_db.size:
        shifted = np.empty_like(target_gr_db)
        shifted[:-la_steps] = target_gr_db[la_steps:]
        shifted[-la_steps:] = target_gr_db[-1]
        target_gr_db = np.minimum(target_gr_db, shifted)

    gr_db = _smooth_envelope(
        target_gr_db,
        control_hz=control_hz,
        attack_ms=cfg.attack_ms,
        hold_ms=cfg.hold_ms,
        release_ms=cfg.release_ms,
    )
    return ctrl_t, gr_db


def true_peak_limit(
    audio: AudioBuffer,
    ceiling_dbtp: float = -1.0,
    lookahead_ms: float = 5.0,
    release_ms: float = 65.0,
) -> AudioBuffer:
    """Lookahead 4x-oversampled true-peak brickwall limiter."""
    sr = audio.sample_rate
    x = audio.samples.copy()
    n = audio.num_samples
    if n == 0:
        return audio

    ceiling_lin = 10.0 ** ((ceiling_dbtp - 0.04) / 20.0)
    peak_env = oversample_4x_peak_envelope(x)
    if float(np.max(peak_env)) <= ceiling_lin:
        return AudioBuffer(x, sr)

    ctrl_hz = 2000
    block = max(1, int(round(sr / float(ctrl_hz))))
    num_blocks = int(math.ceil(n / float(block)))
    padded_len = num_blocks * block
    padded = np.zeros(padded_len, dtype=np.float64)
    padded[:n] = peak_env
    block_peaks = np.max(padded.reshape(num_blocks, block), axis=1)

    req_gain = np.minimum(1.0, ceiling_lin / np.maximum(block_peaks, _EPS))
    req_gr_db = 20.0 * np.log10(np.maximum(req_gain, _EPS))

    la_blocks = max(1, int(round(lookahead_ms * ctrl_hz / 1000.0)))
    la_gr = req_gr_db.copy()
    for offset in range(1, la_blocks + 1):
        la_gr[:-offset] = np.minimum(la_gr[:-offset], req_gr_db[offset:])

    smooth_gr_db = _smooth_envelope(
        la_gr,
        control_hz=ctrl_hz,
        attack_ms=max(0.8, lookahead_ms * 0.35),
        hold_ms=2.0,
        release_ms=release_ms,
    )
    final_gr_db = np.minimum(smooth_gr_db, req_gr_db)

    block_centers = (np.arange(num_blocks, dtype=np.float64) + 0.5) * block
    sample_idx = np.arange(n, dtype=np.float64)
    gain_sample = 10.0 ** (np.interp(sample_idx, block_centers, final_gr_db) / 20.0)
    y = x * gain_sample[np.newaxis, :]

    post_peak = float(np.max(oversample_4x_peak_envelope(y)))
    strict_ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    if post_peak > strict_ceiling:
        y *= strict_ceiling / post_peak

    return AudioBuffer(y, sr)


def _align_bgm_to_voice(bgm: AudioBuffer, target_samples: int, target_sr: int) -> AudioBuffer:
    """Resample, convert to stereo, and loop/trim BGM to match narration length cleanly."""
    st = bgm.to_stereo()
    if st.sample_rate != target_sr:
        st = AudioBuffer(resample_linear(st.samples, st.sample_rate, target_sr), target_sr)

    n = st.num_samples
    if n == target_samples:
        return st
    if n > target_samples:
        out = st.samples[:, :target_samples].copy()
        fade = min(int(0.08 * target_sr), target_samples)
        if fade > 1:
            out[:, -fade:] *= np.linspace(1.0, 0.0, fade)
        return AudioBuffer(out, target_sr)

    xf = min(int(0.1 * target_sr), max(1, n // 4))
    out = np.zeros((2, target_samples), dtype=np.float64)
    pos = 0
    while pos < target_samples:
        chunk = st.samples.copy()
        rem = target_samples - pos
        take = min(n, rem)
        if pos > 0 and xf > 1 and take > xf:
            fade_in = np.linspace(0.0, 1.0, xf)
            fade_out = 1.0 - fade_in
            out[:, pos : pos + xf] = out[:, pos : pos + xf] * fade_out + chunk[:, :xf] * fade_in
            out[:, pos + xf : pos + take] = chunk[:, xf:take]
        else:
            out[:, pos : pos + take] = chunk[:, :take]
        pos += max(1, n - xf)
    return AudioBuffer(out, target_sr)


def mix_and_master(
    voice: AudioBuffer,
    bgm: AudioBuffer | None = None,
    *,
    preset: str | MixPreset = "youtube-doc",
    target_lufs: float | None = None,
    true_peak_dbtp: float | None = None,
    ducking: DuckingConfig | None = None,
    voice_cleanup: VoiceCleanupConfig | None = None,
    enable_voice_cleanup: bool = True,
) -> MixResult:
    """Full mastering pipeline: voice cleanup -> lookahead BGM ducking -> LUFS norm -> TP limiter."""
    p = get_preset(preset) if isinstance(preset, str) else preset
    tgt_lufs = p.target_lufs if target_lufs is None else float(target_lufs)
    tp_ceiling = p.true_peak_dbtp if true_peak_dbtp is None else float(true_peak_dbtp)
    duck_cfg = ducking if ducking is not None else DuckingConfig.from_preset(p)
    vc_cfg = voice_cleanup if voice_cleanup is not None else VoiceCleanupConfig.from_preset(p)

    sr = voice.sample_rate
    v_stereo = voice.to_stereo()
    v_proc = process_voice_chain(v_stereo, vc_cfg) if enable_voice_cleanup else v_stereo

    n = v_proc.num_samples
    if bgm is not None and bgm.num_samples > 0:
        bgm_aligned = _align_bgm_to_voice(bgm, n, sr)
        bgm_trim = 10.0 ** (duck_cfg.bgm_gain_db / 20.0)
        bgm_before = AudioBuffer(bgm_aligned.samples * bgm_trim, sr)

        gr_times_s, gr_db = compute_ducking_envelope(v_proc, duck_cfg, control_hz=1000)
        sample_t = np.arange(n, dtype=np.float64) / float(sr)
        duck_lin = 10.0 ** (np.interp(sample_t, gr_times_s, gr_db) / 20.0)
        bgm_ducked = AudioBuffer(bgm_before.samples * duck_lin[np.newaxis, :], sr)
    else:
        bgm_before = AudioBuffer(np.zeros((2, n), dtype=np.float64), sr)
        bgm_ducked = AudioBuffer(np.zeros((2, n), dtype=np.float64), sr)
        gr_times_s = np.linspace(0.0, v_proc.duration_s, max(2, int(v_proc.duration_s * 100)))
        gr_db = np.zeros_like(gr_times_s)

    raw_sum = AudioBuffer(v_proc.samples + bgm_ducked.samples, sr)
    loudness_before = measure_loudness(AudioBuffer(v_stereo.samples + bgm_before.samples, sr))

    current = raw_sum
    total_gain_db = 0.0
    for _ in range(6):
        rep = measure_loudness(current)
        if rep.integrated_lufs <= -69.5:
            break
        delta_db = tgt_lufs - rep.integrated_lufs
        if abs(delta_db) < 0.05 and rep.true_peak_dbtp <= tp_ceiling + 0.02:
            break
        gain_lin = 10.0 ** (delta_db / 20.0)
        total_gain_db += delta_db
        boosted = AudioBuffer(current.samples * gain_lin, sr)
        current = true_peak_limit(boosted, ceiling_dbtp=tp_ceiling)

    current = true_peak_limit(current, ceiling_dbtp=tp_ceiling)
    loudness_after = measure_loudness(current)
    max_duck_gr_db = float(np.min(gr_db)) if gr_db.size else 0.0

    return MixResult(
        master=current,
        voice_processed=v_proc,
        bgm_before=bgm_before,
        bgm_ducked=bgm_ducked,
        gain_reduction_db=gr_db,
        gr_times_s=gr_times_s,
        loudness_before=loudness_before,
        loudness_after=loudness_after,
        target_lufs=tgt_lufs,
        true_peak_ceiling_dbtp=tp_ceiling,
        preset_name=p.name,
        applied_master_gain_db=total_gain_db,
        max_duck_gr_db=max_duck_gr_db,
    )
