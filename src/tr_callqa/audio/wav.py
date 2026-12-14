"""Minimal PCM16 WAV helpers (stdlib only)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def write_pcm16(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write a mono float32 signal as 16-bit PCM WAV."""
    out = Path(path)
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("expected a mono signal")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    out.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out


def read_pcm16(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a mono 16-bit PCM WAV as float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if channels != 1 or width != 2:
        raise ValueError("only mono 16-bit PCM WAV is supported")

    x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return x, sample_rate
