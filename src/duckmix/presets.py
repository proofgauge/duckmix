"""Broadcast and streaming mastering presets for duckmix."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class MixPreset:
    """Complete mastering + sidechain ducking preset."""

    name: str
    label: str
    description: str
    target_lufs: float
    true_peak_dbtp: float
    # Sidechain ducking parameters
    duck_threshold_db: float
    duck_depth_db: float
    duck_attack_ms: float
    duck_hold_ms: float
    duck_release_ms: float
    duck_lookahead_ms: float
    duck_knee_db: float
    # Relative BGM trim before ducking (dB)
    bgm_gain_db: float
    # Voice cleanup parameters
    voice_hpf_hz: float
    voice_presence_hz: float
    voice_presence_db: float
    voice_comp_threshold_db: float
    voice_comp_ratio: float
    voice_comp_knee_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, MixPreset] = {
    "youtube-doc": MixPreset(
        name="youtube-doc",
        label="YouTube Documentary",
        description="YouTube -14 LUFS stereo master with smooth cinematic BGM ducking and crisp voice presence.",
        target_lufs=-14.0,
        true_peak_dbtp=-1.0,
        duck_threshold_db=-28.0,
        duck_depth_db=13.5,
        duck_attack_ms=35.0,
        duck_hold_ms=140.0,
        duck_release_ms=420.0,
        duck_lookahead_ms=30.0,
        duck_knee_db=6.0,
        bgm_gain_db=-7.5,
        voice_hpf_hz=80.0,
        voice_presence_hz=3100.0,
        voice_presence_db=2.2,
        voice_comp_threshold_db=-18.0,
        voice_comp_ratio=3.0,
        voice_comp_knee_db=6.0,
    ),
    "podcast-stereo": MixPreset(
        name="podcast-stereo",
        label="Podcast Stereo",
        description="Apple/Spotify -16 LUFS stereo narration with deeper BGM ducking and gentle vocal warmth.",
        target_lufs=-16.0,
        true_peak_dbtp=-1.0,
        duck_threshold_db=-30.0,
        duck_depth_db=16.0,
        duck_attack_ms=30.0,
        duck_hold_ms=180.0,
        duck_release_ms=480.0,
        duck_lookahead_ms=35.0,
        duck_knee_db=6.0,
        bgm_gain_db=-9.0,
        voice_hpf_hz=85.0,
        voice_presence_hz=2800.0,
        voice_presence_db=1.8,
        voice_comp_threshold_db=-20.0,
        voice_comp_ratio=2.8,
        voice_comp_knee_db=8.0,
    ),
    "broadcast-ebu": MixPreset(
        name="broadcast-ebu",
        label="Broadcast EBU R128",
        description="EBU R128 / ITU-R BS.1770-4 -23 LUFS broadcast delivery with conservative headroom and transparent ducking.",
        target_lufs=-23.0,
        true_peak_dbtp=-1.0,
        duck_threshold_db=-32.0,
        duck_depth_db=11.0,
        duck_attack_ms=45.0,
        duck_hold_ms=160.0,
        duck_release_ms=520.0,
        duck_lookahead_ms=35.0,
        duck_knee_db=8.0,
        bgm_gain_db=-8.5,
        voice_hpf_hz=75.0,
        voice_presence_hz=3000.0,
        voice_presence_db=1.4,
        voice_comp_threshold_db=-22.0,
        voice_comp_ratio=2.2,
        voice_comp_knee_db=8.0,
    ),
    "shorts-punch": MixPreset(
        name="shorts-punch",
        label="Shorts / Reels Punch",
        description="High-impact -13 LUFS vertical video master with fast sidechain recovery and forward vocal compression.",
        target_lufs=-13.0,
        true_peak_dbtp=-1.0,
        duck_threshold_db=-26.0,
        duck_depth_db=12.0,
        duck_attack_ms=20.0,
        duck_hold_ms=90.0,
        duck_release_ms=260.0,
        duck_lookahead_ms=25.0,
        duck_knee_db=4.0,
        bgm_gain_db=-6.0,
        voice_hpf_hz=95.0,
        voice_presence_hz=3400.0,
        voice_presence_db=2.8,
        voice_comp_threshold_db=-16.0,
        voice_comp_ratio=3.8,
        voice_comp_knee_db=5.0,
    ),
}


def get_preset(name: str) -> MixPreset:
    """Return a preset by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {name!r}. Valid presets: {valid}")
    return PRESETS[key]


def list_presets() -> list[MixPreset]:
    """Return all built-in presets in display order."""
    return list(PRESETS.values())
