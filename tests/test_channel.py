import numpy as np

from tr_callqa.audio.channel import (
    bandpass_fft,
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
