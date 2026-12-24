"""Pure-NumPy biquad IIR filtering & 4x oversampling helpers."""

from __future__ import annotations

import math

import numpy as np


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def apply_biquad(
    samples: np.ndarray,
    b: tuple[float, float, float],
    a: tuple[float, float, float],
) -> np.ndarray:
    """Apply a causal 2nd-order IIR biquad filter accurately using FFT linear convolution.

    Accepts (N,) or (C, N) float64 arrays and returns the same shape.
    Zero-pads past the pole decay tail (<-160 dB) so circular convolution matches
    exact causal time-domain Direct Form II Transposed filtering to ~1e-8.
    """
    is_1d = samples.ndim == 1
    x = samples[np.newaxis, :] if is_1d else np.asarray(samples, dtype=np.float64)
    c, n = x.shape
    if n == 0:
        return samples.copy()

    a0, a1, a2 = a
    b0, b1, b2 = b[0] / a0, b[1] / a0, b[2] / a0
    a1 /= a0
    a2 /= a0

    disc = a1 * a1 - 4.0 * a2
    if disc < 0.0:
        pole_r = math.sqrt(max(a2, 0.0))
    else:
        s = math.sqrt(disc)
        pole_r = max(abs(-a1 + s) * 0.5, abs(-a1 - s) * 0.5)
    pole_r = min(max(pole_r, 1e-6), 0.9995)
    decay_len = int(math.ceil(-18.4 / math.log(pole_r)))
    pad = min(max(2048, decay_len), 65536)
    n_fft = _next_pow2(n + pad)

    omega = 2.0 * np.pi * np.fft.rfftfreq(n_fft)
    z1 = np.exp(-1j * omega)
    z2 = z1 * z1
    h = (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)

    spec = np.fft.rfft(x, n=n_fft, axis=-1)
    y = np.fft.irfft(spec * h[np.newaxis, :], n=n_fft, axis=-1)[:, :n]
    return y[0] if is_1d else y


def highpass_biquad(cutoff_hz: float, sample_rate: int, q: float = 0.7071067811865476) -> tuple[
    tuple[float, float, float], tuple[float, float, float]
]:
    """RBJ Audio EQ Cookbook 2nd-order Butterworth high-pass biquad."""
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return (b0, b1, b2), (a0, a1, a2)


def lowpass_biquad(cutoff_hz: float, sample_rate: int, q: float = 0.7071067811865476) -> tuple[
    tuple[float, float, float], tuple[float, float, float]
]:
    """RBJ 2nd-order Butterworth low-pass biquad."""
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return (b0, b1, b2), (a0, a1, a2)


def peaking_biquad(
    center_hz: float,
    sample_rate: int,
    gain_db: float,
    q: float = 1.1,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """RBJ peaking EQ biquad."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * center_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * amp
    a0 = 1.0 + alpha / amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / amp
    return (b0, b1, b2), (a0, a1, a2)


def k_weighting_biquads(sample_rate: int) -> tuple[
    tuple[tuple[float, float, float], tuple[float, float, float]],
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    """ITU-R BS.1770-4 K-weighting stage-1 (high-shelf) & stage-2 (RLB high-pass) coefficients."""
    if sample_rate == 48000:
        stage1 = (
            (1.53512485958697, -2.69169618940638, 1.19839281085285),
            (1.0, -1.69065929318241, 0.73248077421585),
        )
        stage2 = (
            (1.0, -2.0, 1.0),
            (1.0, -1.99004745483398, 0.99007225036621),
        )
        return stage1, stage2

    db = 3.999843853973347
    f0 = 1681.974450955533
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sample_rate)
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b0 = (vh + vb * k / q + k * k) / a0
    b1 = 2.0 * (k * k - vh) / a0
    b2 = (vh - vb * k / q + k * k) / a0
    a1 = 2.0 * (k * k - 1.0) / a0
    a2 = (1.0 - k / q + k * k) / a0
    stage1 = ((b0, b1, b2), (1.0, a1, a2))

    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / sample_rate)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    a1_hp = 2.0 * (k_hp * k_hp - 1.0) / a0_hp
    a2_hp = (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp
    stage2 = ((1.0, -2.0, 1.0), (1.0, a1_hp, a2_hp))
    return stage1, stage2


def oversample_4x_peak_envelope(samples: np.ndarray) -> np.ndarray:
    """Compute per-sample 4x oversampled true-peak envelope across all channels."""
    x = samples[np.newaxis, :] if samples.ndim == 1 else np.asarray(samples, dtype=np.float64)
    c, n = x.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    block = 32768
    ov = 256
    step = block - 2 * ov
    peak_env = np.zeros(n, dtype=np.float64)

    if n <= block:
        n_fft = _next_pow2(n)
        out_len = n_fft * 4
        spec = np.fft.rfft(x, n=n_fft, axis=-1)
        up_spec = np.zeros((c, out_len // 2 + 1), dtype=np.complex128)
        up_spec[:, : spec.shape[1]] = spec
        up = np.fft.irfft(up_spec, n=out_len, axis=-1)[:, : n * 4] * 4.0
        peak_env[:] = np.max(np.abs(up).reshape(c, n, 4), axis=(0, 2))
        return peak_env

    for start in range(0, n, step):
        seg_start = max(0, start - ov)
        seg_end = min(n, start + step + ov)
        seg = x[:, seg_start:seg_end]
        seg_n = seg.shape[1]
        n_fft = _next_pow2(seg_n)
        out_len = n_fft * 4
        spec = np.fft.rfft(seg, n=n_fft, axis=-1)
        up_spec = np.zeros((c, out_len // 2 + 1), dtype=np.complex128)
        up_spec[:, : spec.shape[1]] = spec
        up = np.fft.irfft(up_spec, n=out_len, axis=-1)[:, : seg_n * 4] * 4.0
        local_peaks = np.max(np.abs(up).reshape(c, seg_n, 4), axis=(0, 2))

        keep_l = start - seg_start
        keep_r = min(seg_n, keep_l + step)
        dst_r = min(n, start + (keep_r - keep_l))
        peak_env[start:dst_r] = local_peaks[keep_l : keep_l + (dst_r - start)]

    return peak_env
