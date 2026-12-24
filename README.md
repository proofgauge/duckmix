# duckmix

**Broadcast YouTube narration mastering & automatic lookahead sidechain BGM ducking** — pure-NumPy ITU-R BS.1770-4 / EBU R128 loudness normalization, smooth lookahead sidechain ducking, voice cleanup chain, 4× oversampled true-peak limiting, visual broadcast metering proof sheets, and a local dark-mode Web UI (`duckmix studio`).

![duckmix live playhead demo](docs/demo.gif)

---

## Broadcast Metering Proof Sheet

![duckmix broadcast metering proof sheet](docs/proof-sheet.png)

---

## Features

- **ITU-R BS.1770-4 / EBU R128 Loudness Engine (pure NumPy)**:
  - Two-stage K-weighting biquad filter (exact 48 kHz ITU constants + bilinear transform for any sample rate)
  - Momentary (400 ms), Short-Term (3 s), Integrated LUFS (absolute `-70 LUFS` + relative `-10 LU` gating), and Loudness Range (LRA)
  - 4× oversampled True-Peak detector & lookahead brickwall limiter (`-1.0 dBTP`)
- **Smooth Lookahead Sidechain BGM Ducking**:
  - Band-limited voice sidechain detector (150 Hz–4.5 kHz) so mic rumble never false-triggers
  - Configurable threshold, duck depth (dB), lookahead (ms), attack, hold, release, and soft knee
  - Dips BGM right before each narration syllable and swells back smoothly during pauses
- **Voice Cleanup Chain**:
  - High-pass rumble filter, subtle de-mud cut, vocal presence EQ, and soft-knee RMS compressor with auto-makeup
- **4 Broadcast & Streaming Presets**:
  | Preset | Target Loudness | True Peak | Duck Depth | Use Case |
  | --- | ---: | ---: | ---: | --- |
  | `youtube-doc` | **-14.0 LUFS** | -1.0 dBTP | -13.5 dB | YouTube documentaries & explainers |
  | `podcast-stereo` | **-16.0 LUFS** | -1.0 dBTP | -16.0 dB | Apple Podcasts / Spotify stereo |
  | `broadcast-ebu` | **-23.0 LUFS** | -1.0 dBTP | -11.0 dB | EBU R128 broadcast delivery |
  | `shorts-punch` | **-13.0 LUFS** | -1.0 dBTP | -12.0 dB | YouTube Shorts / Reels / TikTok |
- **Local Web UI (`duckmix studio`)**:
  - Dark-mode console with preset selector, live LUFS/ducking sliders, real-time envelope chart, A/B `<audio>` auditioning (Master vs. Raw), and one-click WAV/MP3 export.
- **Built-in Synthetic Demo**:
  - Run end-to-end mastering, tests, and proof sheets with zero external audio files.

---

## Installation

```bash
pip install -e .
# With dev tools (pytest, ruff):
pip install -e ".[dev]"
```

WAV reading & writing works out of the box with zero external dependencies. MP3/M4A/FLAC/OGG transcoding automatically uses `ffmpeg` when installed on `PATH`.

---

## Quick Start

### 1. Mix & master narration + BGM
```bash
duckmix mix --voice narration.wav --bgm soundtrack.wav -o master.wav --preset youtube-doc
```

### 2. Override ducking or loudness targets
```bash
duckmix mix --voice narration.wav --bgm soundtrack.wav -o master.mp3 \
  --preset youtube-doc --target-lufs -14.0 --duck-depth 15.0 --duck-release 450 --json
```

### 3. Analyze any audio file (EBU R128 / ITU-R BS.1770-4)
```bash
duckmix analyze master.wav
```

### 4. Generate an end-to-end synthetic demo + proof sheet
```bash
duckmix demo -o demo-master.wav --preset youtube-doc --proof-sheet proof.png
```

### 5. Launch the interactive local Web UI
```bash
duckmix studio --open
```

---

## Python Library API

```python
from duckmix import generate_demo_tracks, mix_and_master, write_audio

voice, bgm = generate_demo_tracks(duration_s=12.0, sample_rate=48000)
result = mix_and_master(voice, bgm, preset="youtube-doc")

print(result.summary_dict())
write_audio("master.wav", result.master)
```

---

## License

MIT License — Copyright (c) 2026 proofgauge.
