"""Calibration and selective-prediction utilities."""

from __future__ import annotations

import numpy as np


def reliability_curve(
    y_true: list[int],
    y_prob: list[float],
    n_bins: int = 10,
) -> list[dict]:
    truth = np.asarray(y_true, dtype=float)
    prob = np.asarray(y_prob, dtype=float)
    if truth.shape != prob.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if np.any((prob < 0.0) | (prob > 1.0)):
        raise ValueError("y_prob must be in [0, 1]")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for index in range(n_bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (prob >= lower) & (prob < upper if index < n_bins - 1 else prob <= upper)
        count = int(mask.sum())
        rows.append(
            {
                "bin": index,
                "lower": round(float(lower), 4),
                "upper": round(float(upper), 4),
                "count": count,
                "mean_confidence": round(float(prob[mask].mean()), 4) if count else None,
                "accuracy": round(float(truth[mask].mean()), 4) if count else None,
            }
        )
    return rows


def expected_calibration_error(
    y_true: list[int],
    y_prob: list[float],
    n_bins: int = 10,
) -> float | None:
    truth = np.asarray(y_true, dtype=float)
    if truth.size == 0:
        return None
    total = 0.0
    for row in reliability_curve(y_true, y_prob, n_bins=n_bins):
        if row["count"]:
            total += (row["count"] / truth.size) * abs(row["accuracy"] - row["mean_confidence"])
    return round(float(total), 4)


def brier_score(y_true: list[int], y_prob: list[float]) -> float | None:
    truth = np.asarray(y_true, dtype=float)
    prob = np.asarray(y_prob, dtype=float)
    if truth.shape != prob.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if truth.size == 0:
        return None
    if np.any((prob < 0.0) | (prob > 1.0)):
        raise ValueError("y_prob must be in [0, 1]")
    return round(float(np.mean((prob - truth) ** 2)), 4)


def calibration_slope_intercept(
    y_true: list[float],
    y_pred: list[float],
) -> tuple[float, float] | None:
    """OLS calibration of observed human scores on judge scores."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if truth.size < 2 or truth.std() == 0.0 or pred.std() == 0.0:
        return None
    slope, intercept = np.polyfit(pred, truth, 1)
    return round(float(slope), 4), round(float(intercept), 4)


def risk_coverage_curve(
    confidences: list[float],
    correct: list[int],
) -> list[dict]:
    conf = np.asarray(confidences, dtype=float)
    hits = np.asarray(correct, dtype=float)
    if conf.shape != hits.shape:
        raise ValueError("confidences and correct must have the same shape")
    if np.any((conf < 0.0) | (conf > 1.0)):
        raise ValueError("confidences must be in [0, 1]")
    if conf.size == 0:
        return []

    order = np.argsort(-conf)
    sorted_hits = hits[order]
    rows = []
    cumulative = np.cumsum(sorted_hits)
    for index, hit in enumerate(sorted_hits, start=1):
        rows.append(
            {
                "coverage": round(index / len(sorted_hits), 4),
                "risk": round(float(1.0 - cumulative[index - 1] / index), 4),
                "threshold": round(float(conf[order][index - 1]), 4),
                "accepted": index,
                "correct": int(hit),
            }
        )
    return rows


class IsotonicCalibrator:
    """Monotone calibration with pool-adjacent-violators (PAVA)."""

    def __init__(self) -> None:
        self.x: np.ndarray | None = None
        self.y: np.ndarray | None = None

    def fit(self, y_true: list[int], y_score: list[float]) -> IsotonicCalibrator:
        truth = np.asarray(y_true, dtype=float)
        score = np.asarray(y_score, dtype=float)
        if truth.shape != score.shape:
            raise ValueError("y_true and y_score must have the same shape")
        if truth.size == 0:
            raise ValueError("at least one item is required")

        order = np.argsort(score)
        x = score[order]
        y = truth[order]

        blocks: list[list[float]] = []
        for value in y:
            blocks.append([float(value), 1.0])
            while len(blocks) >= 2:
                left = blocks[-2]
                right = blocks[-1]
                if left[0] / left[1] <= right[0] / right[1]:
                    break
                blocks[-2:] = [[left[0] + right[0], left[1] + right[1]]]

        fitted: list[float] = []
        for total, count in blocks:
            fitted.extend([total / count] * int(count))

        self.x = x
        self.y = np.clip(np.asarray(fitted, dtype=float), 0.0, 1.0)
        return self

    def predict(self, scores: list[float]) -> list[float]:
        if self.x is None or self.y is None:
            raise RuntimeError("calibrator is not fitted")
        values = np.interp(
            np.asarray(scores, dtype=float),
            self.x,
            self.y,
            left=self.y[0],
            right=self.y[-1],
        )
        return [round(float(value), 4) for value in np.clip(values, 0.0, 1.0)]
