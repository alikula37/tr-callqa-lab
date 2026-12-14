"""Agreement metrics for empathy annotations."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np


def _validate_ratings(values: list[float], name: str) -> None:
    for value in values:
        if not 0.0 <= float(value) <= 4.0:
            raise ValueError(f"{name} contains a rating outside [0, 4]: {value}")


def quadratic_weighted_kappa(
    rater_a: list[float],
    rater_b: list[float],
    min_rating: int = 0,
    max_rating: int = 4,
) -> float | None:
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have the same number of items")
    if not rater_a:
        raise ValueError("at least one item is required")
    _validate_ratings(rater_a, "rater_a")
    _validate_ratings(rater_b, "rater_b")

    size = max_rating - min_rating + 1
    observed = np.zeros((size, size), dtype=float)
    for left, right in zip(rater_a, rater_b, strict=True):
        observed[int(round(left)) - min_rating, int(round(right)) - min_rating] += 1

    total = observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    weights = np.array(
        [[(i - j) ** 2 / ((size - 1) ** 2) for j in range(size)] for i in range(size)]
    )
    denominator = float((weights * expected).sum())
    if denominator == 0.0:
        return None
    return float(1.0 - (weights * observed).sum() / denominator)


def cohen_kappa(rater_a: list[int], rater_b: list[int]) -> float | None:
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have the same number of items")
    if not rater_a:
        raise ValueError("at least one item is required")

    labels = sorted(set(rater_a) | set(rater_b))
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=float)
    for left, right in zip(rater_a, rater_b, strict=True):
        matrix[index[left], index[right]] += 1

    total = matrix.sum()
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / total
    observed_agreement = np.trace(matrix) / total
    expected_agreement = np.trace(expected) / total
    if expected_agreement == 1.0:
        return None
    return float((observed_agreement - expected_agreement) / (1.0 - expected_agreement))


def _icc_components(matrix: list[list[float]]) -> tuple[float, float, float, int, int] | None:
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2:
        raise ValueError("matrix must be 2-D")
    data = data[~np.isnan(data).any(axis=1)]
    n, k = data.shape
    if n < 2 or k < 2:
        return None

    grand = data.mean()
    msr = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    residual = data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand
    mse = (residual**2).sum() / ((n - 1) * (k - 1))
    return float(msr), float(msc), float(mse), n, k


def icc_2_1(matrix: list[list[float]]) -> float | None:
    """ICC(2,1): two-way random effects, single rater, absolute agreement."""
    components = _icc_components(matrix)
    if components is None:
        return None
    msr, msc, mse, n, k = components
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    if denominator == 0.0:
        return None
    return float((msr - mse) / denominator)


def icc_2_k(matrix: list[list[float]]) -> float | None:
    """ICC(2,k): reliability of the mean of k raters."""
    components = _icc_components(matrix)
    if components is None:
        return None
    msr, msc, mse, n, _k = components
    denominator = msr + (msc - mse) / n
    if denominator == 0.0:
        return None
    return float((msr - mse) / denominator)


def concordance_correlation_coefficient(
    left: list[float],
    right: list[float],
) -> float | None:
    if len(left) != len(right):
        raise ValueError("inputs must have the same length")
    if len(left) < 2:
        return None
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    mean_x, mean_y = x.mean(), y.mean()
    var_x, var_y = x.var(), y.var()
    covariance = ((x - mean_x) * (y - mean_y)).mean()
    denominator = var_x + var_y + (mean_x - mean_y) ** 2
    if denominator == 0.0:
        return None
    return float(2.0 * covariance / denominator)


def pairwise_qwk(
    ratings: dict[str, dict[str, float]],
) -> list[dict[str, float | str | None]]:
    """Compute pairwise QWK from {task_id: {rater_id: score}}."""
    rater_ids = sorted({rater for task in ratings.values() for rater in task})
    results: list[dict[str, float | str | None]] = []
    for left, right in combinations(rater_ids, 2):
        shared = [
            (task[left], task[right]) for task in ratings.values() if left in task and right in task
        ]
        if not shared:
            continue
        a = [pair[0] for pair in shared]
        b = [pair[1] for pair in shared]
        results.append(
            {
                "rater_a": left,
                "rater_b": right,
                "n": len(shared),
                "qwk": quadratic_weighted_kappa(a, b),
            }
        )
    return results


def group_by_task(
    annotations: list[dict],
    score_key: str = "overall",
) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = defaultdict(dict)
    for annotation in annotations:
        grouped[annotation["task_id"]][annotation["rater_id"]] = float(annotation[score_key])
    return dict(grouped)
