"""Agreement metrics for empathy annotations."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np


def quadratic_weighted_kappa(
    rater_a: list[float],
    rater_b: list[float],
    min_rating: int = 0,
    max_rating: int = 4,
) -> float:
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have the same number of items")
    if not rater_a:
        raise ValueError("at least one item is required")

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
        return 1.0
    return float(1.0 - (weights * observed).sum() / denominator)


def cohen_kappa(rater_a: list[int], rater_b: list[int]) -> float:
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
        return 1.0
    return float((observed_agreement - expected_agreement) / (1.0 - expected_agreement))


def icc_2_1(matrix: list[list[float]]) -> float:
    """ICC(2,1), two-way random effects, single rater, absolute agreement.

    Rows are subjects, columns are raters. Rows with missing values are dropped.
    """
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2:
        raise ValueError("matrix must be 2-D")
    data = data[~np.isnan(data).any(axis=1)]
    n, k = data.shape
    if n < 2 or k < 2:
        raise ValueError("need at least 2 complete subjects and 2 raters")

    grand = data.mean()
    msr = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    residual = data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand
    mse = (residual**2).sum() / ((n - 1) * (k - 1))
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    if denominator == 0.0:
        return 1.0
    return float((msr - mse) / denominator)


def pairwise_qwk(
    ratings: dict[str, dict[str, float]],
) -> list[dict[str, float | str]]:
    """Compute pairwise QWK from {task_id: {rater_id: score}}."""
    rater_ids = sorted({rater for task in ratings.values() for rater in task})
    results: list[dict[str, float | str]] = []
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
                "qwk": round(quadratic_weighted_kappa(a, b), 4),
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
