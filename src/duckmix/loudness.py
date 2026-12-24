"""ITU-R BS.1770-4 / EBU R128 loudness and True Peak measurement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from duckmix.filters import apply_biquad, k_weighting_biquads, oversample_4x_peak_envelope
from duckmix.io import AudioBuffer

_EPS = 1e-12
_SILENCE_LUFS = -70.0


@dataclass
class LoudnessReport:
    """EBU R128 / ITU-R BS.1770-4 loudness measurement summary and time series."""

    integrated_lufs: float
    true_peak_dbtp: float
    sample_peak_dbfs: float
    lra_lu: float
    momentary_max_lufs: float
    short_term_max_lufs: float
    times_s: np.ndarray
    momentary_lufs: np.ndarray
    short_term_lufs: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "integrated_lufs": round(float(self.integrated_lufs), 2),
            "true_peak_dbtp": round(float(self.true_peak_dbtp), 2),
            "sample_peak_dbfs": round(float(self.sample_peak_dbfs), 2),
            "lra_lu": round(float(self.lra_lu), 2),
            "momentary_max_lufs": round(float(self.momentary_max_lufs), 2),
            "short_term_max_lufs": round(float(self.short_term_max_lufs), 2),
        }


def k_weight(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply two-stage ITU-R BS.1770-4 K-weighting filter to (C, N) audio."""
    (b1, a1), (b2, a2) = k_weighting_biquads(sample_rate)
    y = apply_biquad(samples, b1, a1)
    y = apply_biquad(y, b2, a2)
    return y


def _channel_weights(channels: int) -> np.ndarray:
    """ITU-R BS.1770-4 channel weights G_i (1.0 for L/R/C, 1.41 for Ls/Rs)."""
    if channels <= 3:
        return np.ones(channels, dtype=np.float64)
    w = np.ones(channels, dtype=np.float64)
    if channels >= 5:
        w[3] = 0.0  # LFE excluded
        w[4:] = 1.4125375446227544  # +1.5 dB surround
    return w


def measure_true_peak_db(audio: AudioBuffer | np.ndarray) -> float:
    """Measure 4x oversampled True Peak in dBTP."""
    samples = audio.samples if isinstance(audio, AudioBuffer) else np.asarray(audio, dtype=np.float64)
    if samples.size == 0:
        return -120.0
    env = oversample_4x_peak_envelope(samples)
    peak = float(np.max(env)) if env.size else 0.0
    if peak <= _EPS:
        return -120.0
    return 20.0 * math.log10(peak)


def _windowed_loudness(
    weighted_sq: np.ndarray,
    win_samples: int,
    hop_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window loudness in LUFS using cumulative sums for O(N) speed."""
    n = weighted_sq.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if n < win_samples:
        mean_sq = float(np.mean(weighted_sq))
        lufs = -0.691 + 10.0 * math.log10(max(mean_sq, _EPS))
        return np.array([mean_sq]), np.array([max(lufs, -100.0)])

    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(weighted_sq, out=csum[1:])

    starts = np.arange(0, n - win_samples + 1, hop_samples, dtype=np.int64)
    ends = starts + win_samples
    block_energy = (csum[ends] - csum[starts]) / float(win_samples)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_energy, _EPS))
    return block_energy, np.maximum(block_lufs, -100.0)


def measure_loudness(audio: AudioBuffer, hop_ms: float = 100.0) -> LoudnessReport:
    """Measure full ITU-R BS.1770-4 / EBU R128 loudness metrics and time series."""
    sr = audio.sample_rate
    samples = audio.samples
    n = audio.num_samples

    sample_peak = float(np.max(np.abs(samples))) if n > 0 else 0.0
    sample_peak_dbfs = 20.0 * math.log10(sample_peak) if sample_peak > _EPS else -120.0
    true_peak_dbtp = measure_true_peak_db(audio)

    if n == 0 or sample_peak <= _EPS:
        return LoudnessReport(
            integrated_lufs=_SILENCE_LUFS,
            true_peak_dbtp=true_peak_dbtp,
            sample_peak_dbfs=sample_peak_dbfs,
            lra_lu=0.0,
            momentary_max_lufs=_SILENCE_LUFS,
            short_term_max_lufs=_SILENCE_LUFS,
            times_s=np.zeros(0, dtype=np.float64),
            momentary_lufs=np.zeros(0, dtype=np.float64),
            short_term_lufs=np.zeros(0, dtype=np.float64),
        )

    kw = k_weight(samples, sr)
    weights = _channel_weights(audio.channels)
    weighted_sq = np.sum((kw * kw) * weights[:, np.newaxis], axis=0)

    hop_samples = max(1, int(round(sr * hop_ms / 1000.0)))
    m_win = max(1, int(round(sr * 0.4)))
    s_win = max(1, int(round(sr * 3.0)))

    m_energy, m_lufs = _windowed_loudness(weighted_sq, m_win, hop_samples)
    s_energy, s_lufs = _windowed_loudness(weighted_sq, s_win, hop_samples)

    abs_mask = m_lufs > -70.0
    if not np.any(abs_mask):
        integrated = _SILENCE_LUFS
    else:
        ungated_mean = float(np.mean(m_energy[abs_mask]))
        ungated_lufs = -0.691 + 10.0 * math.log10(max(ungated_mean, _EPS))
        rel_thresh = ungated_lufs - 10.0
        rel_mask = m_lufs > rel_thresh
        if np.any(rel_mask):
            gated_mean = float(np.mean(m_energy[rel_mask]))
            integrated = -0.691 + 10.0 * math.log10(max(gated_mean, _EPS))
        else:
            integrated = ungated_lufs

    s_abs_mask = s_lufs > -70.0
    if np.count_nonzero(s_abs_mask) >= 2:
        s_ungated = -0.691 + 10.0 * math.log10(max(float(np.mean(s_energy[s_abs_mask])), _EPS))
        s_rel_mask = s_lufs > (s_ungated - 20.0)
        valid_s = s_lufs[s_rel_mask]
        if valid_s.size >= 2:
            lra_lu = float(np.percentile(valid_s, 95) - np.percentile(valid_s, 10))
        else:
            lra_lu = 0.0
    else:
        lra_lu = 0.0

    num_m = m_lufs.size
    times_s = (np.arange(num_m, dtype=np.float64) * hop_samples + m_win * 0.5) / float(sr)
    if s_lufs.size == 0:
        st_aligned = np.full(num_m, integrated, dtype=np.float64)
    elif s_lufs.size == num_m:
        st_aligned = s_lufs
    else:
        s_times = (np.arange(s_lufs.size, dtype=np.float64) * hop_samples + s_win * 0.5) / float(sr)
        st_aligned = np.interp(times_s, s_times, s_lufs)

    return LoudnessReport(
        integrated_lufs=float(integrated),
        true_peak_dbtp=float(true_peak_dbtp),
        sample_peak_dbfs=float(sample_peak_dbfs),
        lra_lu=max(0.0, float(lra_lu)),
        momentary_max_lufs=float(np.max(m_lufs)) if m_lufs.size else _SILENCE_LUFS,
        short_term_max_lufs=float(np.max(s_lufs)) if s_lufs.size else _SILENCE_LUFS,
        times_s=times_s,
        momentary_lufs=m_lufs,
        short_term_lufs=st_aligned,
    )
