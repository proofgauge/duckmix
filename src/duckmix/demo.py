"""Built-in synthetic documentary narration + stereo musical BGM generator."""

from __future__ import annotations

import numpy as np

from duckmix.filters import apply_biquad, highpass_biquad, lowpass_biquad, peaking_biquad
from duckmix.io import AudioBuffer


def _make_speech_phrase(
    sr: int,
    duration_s: float,
    seed: int,
    base_f0: float = 126.0,
) -> np.ndarray:
    """Synthesize a natural-sounding formant-modulated narration phrase."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)

    f0 = base_f0 * (
        1.0
        + 0.09 * np.sin(2.0 * np.pi * 0.45 * t + rng.uniform(0, 6.28))
        - 0.07 * (t / max(duration_s, 1e-6))
        + 0.03 * np.sin(2.0 * np.pi * 2.1 * t)
    )
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)

    glottal = np.zeros(n, dtype=np.float64)
    for h in range(1, 16):
        glottal += (1.0 / (h ** 1.15)) * np.sin(h * phase)
    glottal /= np.max(np.abs(glottal)) + 1e-9

    breath = rng.normal(0.0, 0.08, n)
    b_bp, a_bp = highpass_biquad(1800.0, sr)
    breath = apply_biquad(breath, b_bp, a_bp)

    raw = glottal * 0.85 + breath * 0.35

    for f_hz, gain_db, q in [(520.0, 7.5, 3.2), (1550.0, 5.0, 4.0), (2650.0, 3.5, 4.5)]:
        b, a = peaking_biquad(f_hz, sr, gain_db, q=q)
        raw = apply_biquad(raw, b, a)
    b_lp, a_lp = lowpass_biquad(5200.0, sr)
    raw = apply_biquad(raw, b_lp, a_lp)

    syl_rate = 3.7 + rng.uniform(-0.3, 0.4)
    syl = 0.5 + 0.5 * np.sin(2.0 * np.pi * syl_rate * t - np.pi * 0.5)
    syl = np.power(np.clip(syl, 0.0, 1.0), 0.75)
    word_mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.9 * t + 0.4)
    env = syl * word_mod

    fade = min(int(0.06 * sr), n // 4)
    if fade > 1:
        env[:fade] *= np.linspace(0.0, 1.0, fade)
        env[-fade:] *= np.linspace(1.0, 0.0, fade)

    rumble = 0.035 * np.sin(2.0 * np.pi * 45.0 * t)
    return raw * env * 0.42 + rumble * env


def generate_demo_tracks(
    duration_s: float = 12.0,
    sample_rate: int = 48000,
    seed: int = 42,
) -> tuple[AudioBuffer, AudioBuffer]:
    """Generate a realistic synthetic (voice, bgm) pair for testing, CLI demos, and proof sheets."""
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    voice_mono = np.zeros(n, dtype=np.float64)
    phrases = [
        (0.08, 0.34, 124.0),
        (0.46, 0.72, 130.0),
        (0.81, 0.95, 121.0),
    ]
    for idx, (s_frac, e_frac, f0) in enumerate(phrases):
        s_i = int(round(s_frac * n))
        e_i = int(round(e_frac * n))
        if e_i > s_i + 100:
            phrase = _make_speech_phrase(sample_rate, (e_i - s_i) / float(sample_rate), seed + idx, f0)
            m = min(phrase.size, e_i - s_i)
            voice_mono[s_i : s_i + m] += phrase[:m]

    voice_buf = AudioBuffer(np.vstack([voice_mono, voice_mono]), sample_rate)

    chords = [
        (146.83, 220.00, 261.63, 349.23),  # Dm7
        (116.54, 174.61, 233.08, 293.66),  # Bbmaj7
        (174.61, 220.00, 261.63, 329.63),  # Fmaj7
        (130.81, 196.00, 246.94, 329.63),  # Cmaj7
    ]
    bgm_l = np.zeros(n, dtype=np.float64)
    bgm_r = np.zeros(n, dtype=np.float64)
    seg_len = n // len(chords)

    for ci, freqs in enumerate(chords):
        s_i = ci * seg_len
        e_i = n if ci == len(chords) - 1 else (ci + 1) * seg_len
        seg_t = t[s_i:e_i]
        seg_n = e_i - s_i
        pad_l = np.zeros(seg_n, dtype=np.float64)
        pad_r = np.zeros(seg_n, dtype=np.float64)
        for fi, freq in enumerate(freqs):
            detune = 1.0 + (0.0028 if fi % 2 == 0 else -0.0025)
            pad_l += 0.16 * np.sin(2.0 * np.pi * freq * seg_t)
            pad_l += 0.05 * np.sin(2.0 * np.pi * (freq * 2.0) * seg_t + 0.3)
            pad_r += 0.16 * np.sin(2.0 * np.pi * (freq * detune) * seg_t + 0.6)
            pad_r += 0.05 * np.sin(2.0 * np.pi * (freq * 2.0 * detune) * seg_t + 1.1)

        pulse = 0.78 + 0.22 * np.sin(2.0 * np.pi * 2.0 * seg_t)
        xf = min(int(0.12 * sample_rate), seg_n // 4)
        c_env = np.ones(seg_n, dtype=np.float64)
        if xf > 1:
            c_env[:xf] = np.linspace(0.25, 1.0, xf)
            c_env[-xf:] = np.linspace(1.0, 0.25, xf)

        bgm_l[s_i:e_i] = pad_l * pulse * c_env
        bgm_r[s_i:e_i] = pad_r * pulse * c_env

    arp_freqs = [293.66, 349.23, 440.00, 523.25, 440.00, 349.23]
    step_s = 0.25
    step_n = int(round(step_s * sample_rate))
    for k in range(int(np.ceil(n / float(step_n)))):
        s_i = k * step_n
        e_i = min(n, s_i + step_n)
        local_t = np.arange(e_i - s_i, dtype=np.float64) / float(sample_rate)
        f = arp_freqs[k % len(arp_freqs)]
        pluck = np.exp(-local_t * 9.5) * np.sin(2.0 * np.pi * f * local_t) * 0.09
        pan_l = 0.65 if k % 2 == 0 else 0.35
        pan_r = 1.0 - pan_l
        bgm_l[s_i:e_i] += pluck * pan_l
        bgm_r[s_i:e_i] += pluck * pan_r

    bgm_stereo = np.vstack([bgm_l, bgm_r])
    b_lp, a_lp = lowpass_biquad(6500.0, sample_rate)
    bgm_stereo = apply_biquad(bgm_stereo, b_lp, a_lp)
    peak = float(np.max(np.abs(bgm_stereo))) + 1e-9
    bgm_stereo = bgm_stereo * (0.48 / peak)

    return voice_buf, AudioBuffer(bgm_stereo, sample_rate)
