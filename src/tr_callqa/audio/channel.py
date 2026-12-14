"""Telephone-channel simulation for synthetic call audio.

The goal is not physical fidelity. The goal is a deterministic, reproducible
distribution shift that is closer to narrowband call-center audio than clean
16 kHz TTS.
"""

from __future__ import annotations

import numpy as np

TARGET_SAMPLE_RATE = 8000


def resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Linear resampling. Good enough for fixtures and pipeline tests."""
    signal = np.asarray(x, dtype=np.float32)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError("sample rates must be positive")
    if src_sr == dst_sr or signal.size == 0:
        return signal.copy()

    duration = signal.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    t_src = np.arange(signal.size, dtype=np.float64) / float(src_sr)
    t_dst = np.arange(n_out, dtype=np.float64) / float(dst_sr)
    return np.interp(t_dst, t_src, signal).astype(np.float32)


def lowpass_fft(x: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    """Low-pass with an FFT mask, used before decimation to avoid aliasing."""
    signal = np.asarray(x, dtype=np.float32)
    if signal.size == 0:
        return signal.copy()

    cutoff_hz = min(cutoff_hz, sample_rate / 2.0 - 1.0)
    if cutoff_hz <= 0.0:
        return np.zeros_like(signal)

    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(signal.size, d=1.0 / sample_rate)
    spectrum[freqs > cutoff_hz] = 0.0
    return np.fft.irfft(spectrum, n=signal.size).astype(np.float32)


def bandpass_fft(
    x: np.ndarray,
    sample_rate: int,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
) -> np.ndarray:
    """Zero out frequencies outside the telephony band using an FFT mask."""
    signal = np.asarray(x, dtype=np.float32)
    if signal.size == 0:
        return signal.copy()

    nyquist = sample_rate / 2.0
    high_hz = min(high_hz, nyquist - 1.0)
    if low_hz >= high_hz:
        return signal.copy()

    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(signal.size, d=1.0 / sample_rate)
    spectrum[(freqs < low_hz) | (freqs > high_hz)] = 0.0
    return np.fft.irfft(spectrum, n=signal.size).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at a target SNR."""
    signal = np.asarray(x, dtype=np.float32)
    if signal.size == 0:
        return signal.copy()

    power = float(np.mean(signal**2))
    if power <= 0.0:
        return signal.copy()

    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.size).astype(np.float32)
    return signal + noise


def packet_loss(
    x: np.ndarray,
    sample_rate: int,
    loss_rate: float,
    rng: np.random.Generator,
    packet_ms: int = 20,
) -> np.ndarray:
    """Zero out random packets to mimic VoIP loss."""
    signal = np.asarray(x, dtype=np.float32).copy()
    if signal.size == 0 or loss_rate <= 0.0:
        return signal

    packet = max(1, int(sample_rate * packet_ms / 1000))
    for start in range(0, signal.size, packet):
        if rng.random() < loss_rate:
            signal[start : start + packet] = 0.0
    return signal


def mu_law_quantize(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """Apply mu-law companding and 8-bit quantization.

    Digital silence must stay silent. A naive implementation rounds 0 to the
    positive midpoint, which becomes a full-scale DC signal after peak
    normalization.
    """
    signal = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    silence = np.abs(signal) < 1e-12
    compressed = np.sign(signal) * np.log1p(mu * np.abs(signal)) / np.log1p(mu)
    quantized = np.round((compressed + 1.0) * 127.5) / 127.5 - 1.0
    expanded = np.sign(quantized) * ((1.0 + mu) ** np.abs(quantized) - 1.0) / mu
    expanded[silence] = 0.0
    return expanded.astype(np.float32)


def simulate_telephone_channel(
    x: np.ndarray,
    sample_rate: int,
    seed: int,
    snr_db: float = 20.0,
    loss_rate: float = 0.01,
) -> tuple[np.ndarray, int]:
    """Return narrowband audio and its sample rate."""
    signal = np.asarray(x, dtype=np.float32)
    if signal.size == 0:
        return signal.copy(), TARGET_SAMPLE_RATE
    if not np.isfinite(signal).all():
        raise ValueError("input audio contains non-finite samples")

    rng = np.random.default_rng(seed)
    # Anti-alias before 16 kHz -> 8 kHz decimation.
    signal = lowpass_fft(signal, sample_rate, cutoff_hz=3400.0)
    signal = resample_linear(signal, sample_rate, TARGET_SAMPLE_RATE)
    signal = bandpass_fft(signal, TARGET_SAMPLE_RATE)
    signal = add_noise(signal, snr_db=snr_db, rng=rng)
    signal = packet_loss(signal, TARGET_SAMPLE_RATE, loss_rate=loss_rate, rng=rng)
    signal = mu_law_quantize(signal)

    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    signal = 0.9 * signal / peak if peak > 1e-6 else np.zeros_like(signal)
    return signal.astype(np.float32), TARGET_SAMPLE_RATE
