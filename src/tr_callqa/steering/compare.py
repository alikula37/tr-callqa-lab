"""Paired comparison for steering experiments."""

from __future__ import annotations

import statistics
from collections import defaultdict


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _dimension_means(rows: list[dict]) -> dict[str, float | None]:
    dimensions = sorted({name for row in rows for name in row.get("scores", {})})
    return {
        dimension: _mean(
            [float(row["scores"][dimension]) for row in rows if dimension in row.get("scores", {})]
        )
        for dimension in dimensions
    }


def compare_conditions(
    rows: list[dict],
    baseline: str = "baseline",
    treatment: str = "empathy",
) -> dict:
    conditions: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        conditions[row["condition"]].append(row)

    summary = {
        condition: {
            "n": len(items),
            "mean_overall": _mean(
                [float(item["overall"]) for item in items if item.get("overall") is not None]
            ),
            "mean_scores": _dimension_means(items),
        }
        for condition, items in conditions.items()
    }

    by_task: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_task[row["task_id"]][row["condition"]] = row

    wins = ties = losses = 0
    deltas: list[float] = []
    for task in by_task.values():
        left = task.get(baseline)
        right = task.get(treatment)
        if not left or not right:
            continue
        if left.get("overall") is None or right.get("overall") is None:
            continue
        delta = float(right["overall"]) - float(left["overall"])
        deltas.append(delta)
        if delta > 0:
            wins += 1
        elif delta < 0:
            losses += 1
        else:
            ties += 1

    return {
        "baseline": baseline,
        "treatment": treatment,
        "conditions": summary,
        "paired": {
            "n": wins + ties + losses,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_rate": round(wins / (wins + ties + losses), 4) if (wins + ties + losses) else None,
            "mean_delta": _mean(deltas),
        },
    }
