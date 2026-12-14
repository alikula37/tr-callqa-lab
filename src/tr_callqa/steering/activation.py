"""Activation-steering math (model-independent)."""

from __future__ import annotations

import numpy as np


def contrastive_direction(
    positive: np.ndarray,
    negative: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """Difference-in-means direction from paired hidden states."""
    pos = np.asarray(positive, dtype=np.float32)
    neg = np.asarray(negative, dtype=np.float32)
    if pos.shape != neg.shape:
        raise ValueError("positive and negative must have the same shape")
    direction = pos.mean(axis=0) - neg.mean(axis=0)
    if normalize:
        norm = float(np.linalg.norm(direction))
        if norm > 0:
            direction = direction / norm
    return direction.astype(np.float32)


def apply_steering(hidden: np.ndarray, direction: np.ndarray, alpha: float) -> np.ndarray:
    states = np.asarray(hidden, dtype=np.float32)
    vector = np.asarray(direction, dtype=np.float32)
    if states.shape[-1] != vector.shape[-1]:
        raise ValueError("hidden state and direction dimensions must match")
    return (states + alpha * vector).astype(np.float32)


def dose_response(
    hidden: np.ndarray,
    direction: np.ndarray,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[float, np.ndarray]:
    return {alpha: apply_steering(hidden, direction, alpha) for alpha in alphas}


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float32).ravel()
    b = np.asarray(right, dtype=np.float32).ravel()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)
