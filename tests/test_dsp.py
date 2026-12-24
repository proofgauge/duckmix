"""Tests for voice cleanup, lookahead sidechain ducking, true-peak limiter, and presets."""

from __future__ import annotations

import numpy as np
import pytest

from duckmix.demo import generate_demo_tracks
from duckmix.dsp import (
    DuckingConfig,
    VoiceCleanupConfig,
    compute_ducking_envelope,
    mix_and_master,
    process_voice_chain,
    true_peak_limit,
)
from duckmix.io import AudioBuffer
from duckmix.loudness import measure_true_peak_db
from duckmix.presets import PRESETS


def test_voice_hpf_removes_low_rumble() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    rumble = 0.2 * np.sin(2.0 * np.pi * 35.0 * t)
    buf = AudioBuffer(rumble, sr)
    cleaned = process_voice_chain(buf, VoiceCleanupConfig(hpf_hz=90.0, presence_db=0.0, de_mud_db=0.0, comp_ratio=1.0))
    in_rms = float(np.sqrt(np.mean(rumble ** 2)))
    out_rms = float(np.sqrt(np.mean(cleaned.samples ** 2)))
    atten_db = 20.0 * np.log10(out_rms / in_rms)
    assert atten_db < -12.0


def test_sidechain_ducking_dips_during_speech_and_swells_in_pauses() -> None:
    voice, _ = generate_demo_tracks(duration_s=10.0, sample_rate=48000, seed=7)
    cfg = DuckingConfig(threshold_db=-30.0, depth_db=14.0, attack_ms=30.0, hold_ms=120.0, release_ms=300.0, lookahead_ms=30.0)
    times, gr_db = compute_ducking_envelope(voice, cfg)
    assert times.size == gr_db.size and gr_db.size > 0
    # During first phrase (~2.0 s) BGM should be ducked significantly
    mid_phrase_gr = float(np.interp(2.0, times, gr_db))
    # During pause (~0.2 s before speech starts) BGM should be near 0 dB
    pre_speech_gr = float(np.interp(0.2, times, gr_db))
    assert mid_phrase_gr < -9.0
    assert pre_speech_gr > -0.5


def test_lookahead_starts_ducking_before_voice_onset() -> None:
    sr = 48000
    n = sr * 3
    sig = np.zeros(n, dtype=np.float64)
    onset_s = 1.0
    onset_i = int(onset_s * sr)
    t = np.arange(n - onset_i, dtype=np.float64) / float(sr)
    sig[onset_i:] = 0.35 * np.sin(2.0 * np.pi * 600.0 * t)
    voice = AudioBuffer(sig, sr)

    t_la, gr_la = compute_ducking_envelope(voice, DuckingConfig(lookahead_ms=50.0, attack_ms=15.0, depth_db=14.0))
    t_no, gr_no = compute_ducking_envelope(voice, DuckingConfig(lookahead_ms=0.0, attack_ms=15.0, depth_db=14.0))

    # 20 ms before onset, lookahead envelope is already ducking more than zero-lookahead
    gr_before_la = float(np.interp(onset_s - 0.02, t_la, gr_la))
    gr_before_no = float(np.interp(onset_s - 0.02, t_no, gr_no))
    assert gr_before_la < gr_before_no - 2.0


def test_true_peak_limiter_strictly_respects_ceiling() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    hot = 2.8 * np.sin(2.0 * np.pi * 440.0 * t) + 1.2 * np.sin(2.0 * np.pi * 1760.0 * t)
    limited = true_peak_limit(AudioBuffer(np.vstack([hot, hot]), sr), ceiling_dbtp=-1.0)
    tp = measure_true_peak_db(limited)
    assert tp <= -0.98


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_all_presets_hit_target_lufs_and_true_peak(preset_name: str) -> None:
    voice, bgm = generate_demo_tracks(duration_s=10.0, sample_rate=48000, seed=42)
    res = mix_and_master(voice, bgm, preset=preset_name)
    assert abs(res.loudness_after.integrated_lufs - res.target_lufs) < 0.3
    assert res.loudness_after.true_peak_dbtp <= res.true_peak_ceiling_dbtp + 0.05
    assert res.max_duck_gr_db < -6.0


def test_voice_only_without_bgm_masters_cleanly() -> None:
    voice, _ = generate_demo_tracks(duration_s=6.0, sample_rate=48000, seed=11)
    res = mix_and_master(voice, None, preset="podcast-stereo")
    assert abs(res.loudness_after.integrated_lufs - (-16.0)) < 0.3
    assert res.max_duck_gr_db == 0.0


def test_short_bgm_loops_and_resamples_to_match_voice() -> None:
    voice, _ = generate_demo_tracks(duration_s=8.0, sample_rate=48000, seed=5)
    _, short_bgm = generate_demo_tracks(duration_s=2.5, sample_rate=44100, seed=5)
    res = mix_and_master(voice, short_bgm, preset="youtube-doc")
    assert res.master.sample_rate == 48000
    assert res.master.num_samples == voice.num_samples
    assert abs(res.loudness_after.integrated_lufs - (-14.0)) < 0.3


def test_ducked_bgm_energy_is_lower_under_speech_than_unducked() -> None:
    voice, bgm = generate_demo_tracks(duration_s=10.0, sample_rate=48000, seed=42)
    res = mix_and_master(voice, bgm, preset="youtube-doc")
    sr = voice.sample_rate
    # Speech window [1.2s, 3.0s]
    s, e = int(1.2 * sr), int(3.0 * sr)
    pre_rms = float(np.sqrt(np.mean(res.bgm_before.samples[:, s:e] ** 2)))
    post_rms = float(np.sqrt(np.mean(res.bgm_ducked.samples[:, s:e] ** 2)))
    diff_db = 20.0 * np.log10(post_rms / pre_rms)
    assert diff_db < -8.0
