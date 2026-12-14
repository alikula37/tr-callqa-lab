import numpy as np
import pytest

from tr_callqa.audio.channel import (
    bandpass_fft,
    lowpass_fft,
    mu_law_quantize,
    packet_loss,
    resample_linear,
    simulate_telephone_channel,
)


def test_resample_changes_length() -> None:
    signal = np.zeros(16_000, dtype=np.float32)
    out = resample_linear(signal, 16_000, 8_000)
    assert out.shape == (8_000,)


def test_bandpass_output_is_finite() -> None:
    signal = np.random.default_rng(0).normal(0, 0.1, 8_000).astype(np.float32)
    out = bandpass_fft(signal, 8_000)
    assert out.shape == signal.shape
    assert np.isfinite(out).all()


def test_packet_loss_can_zero_everything() -> None:
    signal = np.ones(1_000, dtype=np.float32)
    out = packet_loss(signal, 8_000, loss_rate=1.0, rng=np.random.default_rng(0))
    assert np.allclose(out, 0.0)


def test_packet_loss_zero_rate_preserves_signal() -> None:
    signal = np.ones(1_000, dtype=np.float32)
    out = packet_loss(signal, 8_000, loss_rate=0.0, rng=np.random.default_rng(0))
    assert np.allclose(out, signal)


def test_mu_law_stays_in_range() -> None:
    signal = np.linspace(-2.0, 2.0, 1_000).astype(np.float32)
    out = mu_law_quantize(signal)
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) <= 1.0


def test_channel_is_deterministic() -> None:
    signal = np.random.default_rng(1).normal(0, 0.1, 16_000).astype(np.float32)
    first, sr_a = simulate_telephone_channel(signal, 16_000, seed=42, loss_rate=0.05)
    second, sr_b = simulate_telephone_channel(signal, 16_000, seed=42, loss_rate=0.05)
    assert sr_a == sr_b == 8_000
    assert np.allclose(first, second)
    assert np.isfinite(first).all()
    assert float(np.max(np.abs(first))) <= 1.0


def test_silence_stays_silent() -> None:
    out, sample_rate = simulate_telephone_channel(
        np.zeros(16_000, dtype=np.float32),
        16_000,
        seed=1,
        snr_db=20.0,
        loss_rate=0.0,
    )
    assert sample_rate == 8_000
    assert np.allclose(out, 0.0)


def test_empty_audio_is_safe() -> None:
    out, sample_rate = simulate_telephone_channel(np.zeros(0, dtype=np.float32), 16_000, seed=1)
    assert out.size == 0
    assert sample_rate == 8_000


def test_non_finite_audio_is_rejected() -> None:
    signal = np.zeros(100, dtype=np.float32)
    signal[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        simulate_telephone_channel(signal, 16_000, seed=1)


def test_mu_law_zero_stays_zero() -> None:
    out = mu_law_quantize(np.zeros(10, dtype=np.float32))
    assert np.allclose(out, 0.0)


def test_lowpass_attenuates_alias() -> None:
    sample_rate = 16_000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    tone = (0.5 * np.sin(2 * np.pi * 6_000 * time)).astype(np.float32)
    filtered = lowpass_fft(tone, sample_rate, cutoff_hz=3_400)
    assert float(np.sqrt(np.mean(filtered**2))) < 0.05
