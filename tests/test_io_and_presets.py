"""Tests for WAV/MP3 audio I/O, resampling, demo generation, and presets."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from duckmix.demo import generate_demo_tracks
from duckmix.io import AudioBuffer, read_audio, write_audio
from duckmix.presets import get_preset, list_presets


@pytest.mark.parametrize("subtype", ["pcm16", "pcm24"])
def test_wav_roundtrip_pcm16_and_pcm24(tmp_path: Path, subtype: str) -> None:
    sr = 48000
    t = np.arange(4800, dtype=np.float64) / float(sr)
    sig = np.vstack([0.5 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.cos(2.0 * np.pi * 660.0 * t)])
    orig = AudioBuffer(sig, sr)
    p = tmp_path / f"test_{subtype}.wav"
    write_audio(p, orig, subtype=subtype)
    loaded = read_audio(p)
    assert loaded.sample_rate == sr
    assert loaded.channels == 2
    assert loaded.num_samples == orig.num_samples
    tol = 1e-3 if subtype == "pcm16" else 1e-5
    assert float(np.max(np.abs(loaded.samples - orig.samples))) < tol


def test_read_audio_with_target_sample_rate(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / float(sr)
    orig = AudioBuffer(0.4 * np.sin(2.0 * np.pi * 500.0 * t), sr)
    p = tmp_path / "mono44k.wav"
    write_audio(p, orig)
    resampled = read_audio(p, target_sr=48000)
    assert resampled.sample_rate == 48000
    assert abs(resampled.duration_s - 1.0) < 0.01


def test_mp3_write_and_read_if_ffmpeg_available(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not available")
    voice, _ = generate_demo_tracks(duration_s=2.0, sample_rate=48000, seed=1)
    mp3_path = tmp_path / "out.mp3"
    write_audio(mp3_path, voice)
    assert mp3_path.exists() and mp3_path.stat().st_size > 1000
    decoded = read_audio(mp3_path)
    assert decoded.channels == 2
    assert decoded.duration_s > 1.8


def test_presets_lookup_and_validation() -> None:
    names = [p.name for p in list_presets()]
    assert set(names) == {"youtube-doc", "podcast-stereo", "broadcast-ebu", "shorts-punch"}
    assert get_preset("YOUTUBE-DOC").target_lufs == -14.0
    assert get_preset("broadcast-ebu").target_lufs == -23.0
    with pytest.raises(ValueError, match="Unknown preset"):
        get_preset("nonexistent-preset")


def test_demo_generator_is_deterministic() -> None:
    v1, b1 = generate_demo_tracks(duration_s=3.0, sample_rate=48000, seed=99)
    v2, b2 = generate_demo_tracks(duration_s=3.0, sample_rate=48000, seed=99)
    assert np.allclose(v1.samples, v2.samples)
    assert np.allclose(b1.samples, b2.samples)
