"""Tests for ITU-R BS.1770-4 / EBU R128 loudness and True Peak measurement."""

from __future__ import annotations

import math

import numpy as np
import pytest

from duckmix.io import AudioBuffer
from duckmix.loudness import k_weight, measure_loudness, measure_true_peak_db


def _stereo_sine(freq_hz: float, amp: float, duration_s: float = 4.0, sr: int = 48000) -> AudioBuffer:
    t = np.arange(int(round(sr * duration_s)), dtype=np.float64) / float(sr)
    sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
    return AudioBuffer(np.vstack([sig, sig]), sr)


def test_itu_1khz_stereo_reference_loudness() -> None:
    # A -20 dBFS peak stereo 997 Hz sine has RMS -23.01 dBFS per channel;
    # sum of 2 channels = -20.0 dB; K-weighting at 997 Hz ~ +0.68 dB cancels -0.691 offset -> ~ -20.0 LUFS.
    amp = 10.0 ** (-20.0 / 20.0)
    buf = _stereo_sine(997.0, amp=amp, duration_s=4.0, sr=48000)
    rep = measure_loudness(buf)
    assert abs(rep.integrated_lufs - (-20.0)) < 0.25
    assert abs(rep.true_peak_dbtp - (-20.0)) < 0.15


def test_silence_returns_floor_lufs() -> None:
    buf = AudioBuffer(np.zeros((2, 48000), dtype=np.float64), 48000)
    rep = measure_loudness(buf)
    assert rep.integrated_lufs == -70.0
    assert rep.true_peak_dbtp == -120.0
    assert rep.lra_lu == 0.0


def test_sample_rate_invariance_44100_vs_48000() -> None:
    amp = 10.0 ** (-18.0 / 20.0)
    r48 = measure_loudness(_stereo_sine(997.0, amp=amp, duration_s=4.0, sr=48000))
    r44 = measure_loudness(_stereo_sine(997.0, amp=amp, duration_s=4.0, sr=44100))
    assert abs(r48.integrated_lufs - r44.integrated_lufs) < 0.2


def test_relative_and_absolute_gating_ignores_silence() -> None:
    sr = 48000
    tone = _stereo_sine(997.0, amp=0.1, duration_s=3.0, sr=sr).samples
    silence = np.zeros((2, sr * 5), dtype=np.float64)
    padded = AudioBuffer(np.concatenate([tone, silence], axis=1), sr)
    r_tone = measure_loudness(AudioBuffer(tone, sr))
    r_padded = measure_loudness(padded)
    assert abs(r_tone.integrated_lufs - r_padded.integrated_lufs) < 0.25


def test_4x_oversampled_true_peak_catches_intersample_peak() -> None:
    # Classic inter-sample peak: fs/4 sine sampled at 45-degree phases has sample peak 0.7071 (-3.01 dBFS)
    # while true continuous peak is 1.0 (0.0 dBTP) -> +3.01 dB higher than sample peak!
    sr = 48000
    n = 4096
    idx = np.arange(n, dtype=np.float64)
    sig = np.sin(0.5 * math.pi * idx + 0.25 * math.pi)
    buf = AudioBuffer(sig, sr)
    sample_peak_db = 20.0 * math.log10(float(np.max(np.abs(sig))))
    tp_db = measure_true_peak_db(buf)
    assert sample_peak_db < -2.9
    assert tp_db > -0.2


def test_k_weighting_attenuates_subbass_and_boosts_high_shelf() -> None:
    sr = 48000
    sub = _stereo_sine(25.0, amp=0.5, duration_s=2.0, sr=sr).samples
    high = _stereo_sine(4000.0, amp=0.5, duration_s=2.0, sr=sr).samples
    sub_kw = k_weight(sub, sr)
    high_kw = k_weight(high, sr)
    sub_gain_db = 20.0 * math.log10(np.sqrt(np.mean(sub_kw ** 2)) / np.sqrt(np.mean(sub ** 2)))
    high_gain_db = 20.0 * math.log10(np.sqrt(np.mean(high_kw ** 2)) / np.sqrt(np.mean(high ** 2)))
    assert sub_gain_db < -4.0
    assert high_gain_db > 3.0


def test_lra_distinguishes_dynamic_from_steady() -> None:
    sr = 48000
    steady = _stereo_sine(997.0, amp=0.2, duration_s=8.0, sr=sr)
    loud = _stereo_sine(997.0, amp=0.45, duration_s=4.0, sr=sr).samples
    soft = _stereo_sine(997.0, amp=0.08, duration_s=4.0, sr=sr).samples
    dynamic = AudioBuffer(np.concatenate([loud, soft], axis=1), sr)
    r_steady = measure_loudness(steady)
    r_dyn = measure_loudness(dynamic)
    assert r_steady.lra_lu < 0.5
    assert r_dyn.lra_lu > 5.0


@pytest.mark.parametrize("amp", [0.05, 0.2, 0.6])
def test_loudness_report_serialization(amp: float) -> None:
    rep = measure_loudness(_stereo_sine(1000.0, amp=amp, duration_s=2.0))
    d = rep.to_dict()
    for key in ("integrated_lufs", "true_peak_dbtp", "sample_peak_dbfs", "lra_lu"):
        assert key in d and isinstance(d[key], float)
