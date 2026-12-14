"""Dependency-free energy VAD for fixtures.

This is not a replacement for Silero VAD. It exists so the pipeline and tests
do not need a heavy dependency; Phase 2 can swap in Silero behind the same
`speech_regions` signature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tr_callqa.audio.wav import read_pcm16


def _rms_frames(samples: np.ndarray, frame_size: int) -> np.ndarray:
    n_frames = int(np.ceil(len(samples) / frame_size))
    padded = np.pad(samples, (0, n_frames * frame_size - len(samples)))
    frames = padded.reshape(n_frames, frame_size)
    return np.sqrt(np.mean(frames**2, axis=1))


def speech_regions(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: int = 30,
    threshold: float = 0.01,
    min_speech_s: float = 0.10,
    min_silence_s: float = 0.10,
) -> list[tuple[float, float]]:
    """Return coarse speech regions in seconds."""
    signal = np.asarray(samples, dtype=np.float32)
    if signal.size == 0 or sample_rate <= 0:
        return []

    frame_size = max(1, int(sample_rate * frame_ms / 1000))
    rms = _rms_frames(signal, frame_size)
    active = rms > threshold
    if not active.any():
        return []

    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_active in enumerate(active):
        if is_active and start is None:
            start = index
        elif not is_active and start is not None:
            intervals.append((start, index))
            start = None
    if start is not None:
        intervals.append((start, len(active)))

    min_silence_frames = max(0, int(min_silence_s * 1000 / frame_ms))
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start - merged[-1][1] <= min_silence_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    min_speech_frames = max(1, int(min_speech_s * 1000 / frame_ms))
    regions = [
        (start * frame_size / sample_rate, end * frame_size / sample_rate)
        for start, end in merged
        if end - start >= min_speech_frames
    ]
    return regions


def speech_regions_from_file(path: str | Path, **kwargs) -> list[tuple[float, float]]:
    samples, sample_rate = read_pcm16(path)
    return speech_regions(samples, sample_rate, **kwargs)
