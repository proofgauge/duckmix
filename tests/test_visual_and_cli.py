"""Tests for visual proof sheet, animated demo GIF, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from duckmix.cli import main
from duckmix.demo import generate_demo_tracks
from duckmix.io import write_audio
from duckmix.visual import render_demo_gif, render_proof_sheet


def test_render_proof_sheet_creates_highres_png(tmp_path: Path) -> None:
    voice, bgm = generate_demo_tracks(duration_s=6.0, sample_rate=48000, seed=42)
    out = tmp_path / "proof.png"
    render_proof_sheet(out, voice=voice, bgm=bgm, width=1920, height=1200)
    assert out.exists() and out.stat().st_size > 40_000
    with Image.open(out) as im:
        assert im.size == (1920, 1200)
        assert im.mode == "RGB"


def test_render_demo_gif_creates_multiframe_animation(tmp_path: Path) -> None:
    voice, bgm = generate_demo_tracks(duration_s=4.0, sample_rate=48000, seed=42)
    out = tmp_path / "demo.gif"
    render_demo_gif(out, voice=voice, bgm=bgm, num_frames=12, fps=10)
    assert out.exists() and out.stat().st_size > 15_000
    with Image.open(out) as im:
        assert getattr(im, "is_animated", False)
        assert getattr(im, "n_frames", 1) == 12


def test_cli_presets_json(capsys) -> None:
    rc = main(["presets", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 4
    assert {d["name"] for d in data} == {"youtube-doc", "podcast-stereo", "broadcast-ebu", "shorts-punch"}


def test_cli_demo_and_analyze_roundtrip(tmp_path: Path, capsys) -> None:
    wav = tmp_path / "demo.wav"
    rc = main(["demo", "-o", str(wav), "--preset", "youtube-doc", "--duration", "6.0", "--json"])
    assert rc == 0
    demo_report = json.loads(capsys.readouterr().out)
    assert abs(demo_report["loudness_after"]["integrated_lufs"] - (-14.0)) < 0.3
    assert wav.exists()

    rc2 = main(["analyze", str(wav), "--json"])
    assert rc2 == 0
    ana_report = json.loads(capsys.readouterr().out)
    assert abs(ana_report["integrated_lufs"] - (-14.0)) < 0.35


def test_cli_mix_custom_files(tmp_path: Path, capsys) -> None:
    voice, bgm = generate_demo_tracks(duration_s=5.0, sample_rate=48000, seed=3)
    v_path = tmp_path / "voice.wav"
    b_path = tmp_path / "bgm.wav"
    out_path = tmp_path / "master.wav"
    write_audio(v_path, voice)
    write_audio(b_path, bgm)

    rc = main([
        "mix",
        "--voice", str(v_path),
        "--bgm", str(b_path),
        "-o", str(out_path),
        "--preset", "broadcast-ebu",
        "--duck-depth", "15.0",
        "--json",
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert abs(rep["loudness_after"]["integrated_lufs"] - (-23.0)) < 0.35
    assert rep["loudness_after"]["true_peak_dbtp"] <= -0.95
    assert out_path.exists()
