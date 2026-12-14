"""TTS backends.

`ToneTTS` is deterministic and dependency-free; it exists so the whole
pipeline can be tested without downloading a speech model or calling a TTS
service. `WavClipTTS` lets you plug in real Turkish clips later.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from tr_callqa.audio.channel import resample_linear
from tr_callqa.audio.wav import read_pcm16


class TTSBackend(Protocol):
    sample_rate: int

    def synthesize(self, text: str, role: str) -> np.ndarray: ...


def _stable_seed(text: str, role: str) -> int:
    digest = hashlib.sha256(f"{role}:{text}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


@dataclass(frozen=True)
class ToneTTS:
    """Speech-like deterministic tone. Not intelligible; for tests only."""

    sample_rate: int = 16_000

    def synthesize(self, text: str, role: str) -> np.ndarray:
        words = max(1, len(text.split()))
        duration = min(6.0, max(0.6, 0.24 * words + 0.35))
        n = max(1, int(duration * self.sample_rate))
        t = np.arange(n, dtype=np.float64) / self.sample_rate
        rng = np.random.default_rng(_stable_seed(text, role))

        base_f0 = 135.0 if role == "agent" else 185.0
        f0 = base_f0 + 12.0 * np.sin(2.0 * np.pi * 0.8 * t + rng.uniform(0, 2 * np.pi))
        phase = 2.0 * np.pi * np.cumsum(f0) / self.sample_rate
        signal = 0.60 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)

        syllable_rate = 4.2
        envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * syllable_rate * t + rng.uniform(0, 2 * np.pi))
        gate = (np.sin(2.0 * np.pi * 2.1 * t + rng.uniform(0, 2 * np.pi)) > -0.25).astype(
            np.float64
        )
        signal = signal * envelope * (0.35 + 0.65 * gate)

        fade = min(n, max(1, int(0.02 * self.sample_rate)))
        signal[:fade] *= np.linspace(0.0, 1.0, fade)
        signal[-fade:] *= np.linspace(1.0, 0.0, fade)
        return (0.18 * signal).astype(np.float32)


@dataclass
class WavClipTTS:
    """Pick a pre-generated clip per role, deterministically by text hash."""

    clips: dict[str, list[Path]]
    sample_rate: int = 16_000

    def synthesize(self, text: str, role: str) -> np.ndarray:
        candidates = self.clips.get(role, [])
        if not candidates:
            raise ValueError(f"no clips for role={role!r}")
        index = _stable_seed(text, role) % len(candidates)
        samples, sr = read_pcm16(candidates[index])
        return resample_linear(samples, sr, self.sample_rate)
