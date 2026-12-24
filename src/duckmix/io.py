"""Audio I/O utilities (pure-Python WAV + optional ffmpeg transcoding for MP3/M4A/FLAC)."""

from __future__ import annotations

import io
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AudioBuffer:
    """Floating-point audio buffer shaped (channels, samples) in [-1, 1]."""

    samples: np.ndarray  # shape (C, N), float64
    sample_rate: int

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim != 2:
            raise ValueError(f"AudioBuffer expects 1D or 2D array, got shape {arr.shape}")
        if self.sample_rate <= 0:
            raise ValueError(f"Invalid sample_rate: {self.sample_rate}")
        self.samples = np.ascontiguousarray(arr, dtype=np.float64)

    @property
    def channels(self) -> int:
        return int(self.samples.shape[0])

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_s(self) -> float:
        return self.num_samples / float(self.sample_rate)

    def to_stereo(self) -> AudioBuffer:
        """Convert mono or multi-channel buffer to 2-channel stereo."""
        if self.channels == 2:
            return AudioBuffer(self.samples.copy(), self.sample_rate)
        if self.channels == 1:
            return AudioBuffer(np.vstack([self.samples[0], self.samples[0]]), self.sample_rate)
        return AudioBuffer(self.samples[:2].copy(), self.sample_rate)

    def to_mono(self) -> np.ndarray:
        """Return 1D mono mixdown (N,)."""
        return np.mean(self.samples, axis=0)


def resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-quality FFT/bandlimited resampling for sample-rate alignment."""
    if src_sr == dst_sr:
        return samples.copy()
    c, n = samples.shape
    new_n = max(1, int(round(n * dst_sr / float(src_sr))))
    out = np.empty((c, new_n), dtype=np.float64)
    for ch in range(c):
        spec = np.fft.rfft(samples[ch])
        new_spec = np.zeros(new_n // 2 + 1, dtype=np.complex128)
        k = min(spec.shape[0], new_spec.shape[0])
        new_spec[:k] = spec[:k]
        out[ch] = np.fft.irfft(new_spec, n=new_n) * (new_n / float(n))
    return out


def _read_wav_bytes(data: bytes) -> AudioBuffer:
    """Read uncompressed PCM (8/16/24/32-bit) or IEEE float32 WAV from bytes."""
    buf = io.BytesIO(data)
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Not a valid RIFF/WAVE file")

    pos = 12
    audio_format = 1
    num_channels = 1
    sample_rate = 48000
    bits_per_sample = 16
    raw_data = b""

    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(chunk_start + chunk_size, len(data))
        if chunk_id == b"fmt ":
            if chunk_size >= 16:
                audio_format, num_channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                    "<HHIIHH", data, chunk_start
                )
                if audio_format == 0xFFFE and chunk_size >= 40:
                    audio_format = struct.unpack_from("<H", data, chunk_start + 24)[0]
        elif chunk_id == b"data":
            raw_data = data[chunk_start:] if chunk_size == 0xFFFFFFFF else data[chunk_start:chunk_end]
            break
        pos = chunk_start + chunk_size + (chunk_size & 1)

    if not raw_data:
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            num_channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            bits_per_sample = wf.getsampwidth() * 8
            raw_data = wf.readframes(wf.getnframes())
            audio_format = 1

    if audio_format == 3 and bits_per_sample == 32:
        arr = np.frombuffer(raw_data, dtype="<f4").astype(np.float64)
    elif audio_format == 1 and bits_per_sample == 16:
        arr = np.frombuffer(raw_data, dtype="<i2").astype(np.float64) / 32768.0
    elif audio_format == 1 and bits_per_sample == 32:
        arr = np.frombuffer(raw_data, dtype="<i4").astype(np.float64) / 2147483648.0
    elif audio_format == 1 and bits_per_sample == 24:
        b = np.frombuffer(raw_data, dtype=np.uint8)
        n_vals = b.size // 3
        b = b[: n_vals * 3].reshape(n_vals, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float64) / 8388608.0
    elif audio_format == 1 and bits_per_sample == 8:
        arr = (np.frombuffer(raw_data, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(
            f"Unsupported WAV format={audio_format}, bits_per_sample={bits_per_sample}"
        )

    n_frames = arr.size // num_channels
    arr = arr[: n_frames * num_channels].reshape(n_frames, num_channels).T
    return AudioBuffer(arr, sample_rate)


def read_audio(path: str | Path, target_sr: int | None = None) -> AudioBuffer:
    """Read an audio file (WAV natively, MP3/M4A/FLAC/OGG via ffmpeg)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    ext = p.suffix.lower()
    if ext in {".wav", ".wave"}:
        buf = _read_wav_bytes(p.read_bytes())
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(f"Cannot decode {ext!r} without ffmpeg installed on PATH.")
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(p),
            "-f",
            "wav",
            "-acodec",
            "pcm_s24le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        buf = _read_wav_bytes(proc.stdout)

    if target_sr is not None and buf.sample_rate != target_sr:
        buf = AudioBuffer(resample_linear(buf.samples, buf.sample_rate, target_sr), target_sr)
    return buf


def encode_wav_bytes(audio: AudioBuffer, subtype: str = "pcm16") -> bytes:
    """Encode an AudioBuffer to WAV bytes (pcm16 or pcm24)."""
    clipped = np.clip(audio.samples, -1.0, 1.0)
    interleaved = clipped.T  # (N, C)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(audio.channels)
        wf.setframerate(audio.sample_rate)
        if subtype == "pcm16":
            wf.setsampwidth(2)
            pcm = np.round(interleaved * 32767.0).astype("<i2")
            wf.writeframes(pcm.tobytes())
        elif subtype == "pcm24":
            wf.setsampwidth(3)
            scaled = np.round(interleaved * 8388607.0).astype(np.int32).ravel()
            packed = np.empty((scaled.size, 3), dtype=np.uint8)
            packed[:, 0] = scaled & 0xFF
            packed[:, 1] = (scaled >> 8) & 0xFF
            packed[:, 2] = (scaled >> 16) & 0xFF
            wf.writeframes(packed.tobytes())
        else:
            raise ValueError(f"Unsupported WAV subtype: {subtype!r}")
    return buf.getvalue()


def write_audio(
    path: str | Path,
    audio: AudioBuffer,
    subtype: str = "pcm16",
    mp3_bitrate: str = "192k",
) -> Path:
    """Write an AudioBuffer to WAV (natively) or MP3/FLAC/OGG (via ffmpeg)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    wav_bytes = encode_wav_bytes(audio, subtype=subtype)

    if ext in {".wav", ".wave"}:
        p.write_bytes(wav_bytes)
        return p

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"Cannot encode {ext!r} without ffmpeg installed on PATH.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp.write(wav_bytes)
        tmp.flush()
        cmd = [ffmpeg, "-y", "-v", "error", "-i", tmp.name]
        if ext == ".mp3":
            cmd += ["-codec:a", "libmp3lame", "-b:a", mp3_bitrate]
        cmd.append(str(p))
        subprocess.run(cmd, capture_output=True, check=True)
    return p
