"""duckmix — Broadcast YouTube narration mastering & sidechain BGM ducking."""

from __future__ import annotations

from duckmix.demo import generate_demo_tracks
from duckmix.dsp import (
    DuckingConfig,
    MixResult,
    VoiceCleanupConfig,
    compute_ducking_envelope,
    mix_and_master,
    process_voice_chain,
    true_peak_limit,
)
from duckmix.io import AudioBuffer, read_audio, write_audio
from duckmix.loudness import (
    LoudnessReport,
    measure_loudness,
    measure_true_peak_db,
)
from duckmix.presets import PRESETS, MixPreset, get_preset, list_presets

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AudioBuffer",
    "DuckingConfig",
    "LoudnessReport",
    "MixPreset",
    "MixResult",
    "PRESETS",
    "VoiceCleanupConfig",
    "compute_ducking_envelope",
    "generate_demo_tracks",
    "get_preset",
    "list_presets",
    "measure_loudness",
    "measure_true_peak_db",
    "mix_and_master",
    "process_voice_chain",
    "read_audio",
    "true_peak_limit",
    "write_audio",
]
