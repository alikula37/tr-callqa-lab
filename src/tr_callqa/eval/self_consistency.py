"""Self-consistency across repeated judge runs."""

from __future__ import annotations

import statistics
from collections import defaultdict

from tr_callqa.empathy.metrics import icc_2_1, icc_2_k, pairwise_qwk


def summarize_self_consistency(rows: list[dict]) -> dict:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(float(row["overall"]))

    per_task = {}
    for task_id, values in grouped.items():
        per_task[task_id] = {
            "n": len(values),
            "mean": round(statistics.mean(values), 4),
            "std": round(statistics.pstdev(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "all_equal": len(set(values)) == 1,
        }

    repeats = sorted({row["repeat"] for row in rows})
    task_ids = sorted(grouped)
    matrix = [
        [
            next(
                (
                    float(row["overall"])
                    for row in rows
                    if row["task_id"] == task_id and row["repeat"] == repeat
                ),
                float("nan"),
            )
            for repeat in repeats
        ]
        for task_id in task_ids
    ]

    ratings = {
        task_id: {
            str(row["repeat"]): float(row["overall"]) for row in rows if row["task_id"] == task_id
        }
        for task_id in task_ids
    }
    return {
        "n_rows": len(rows),
        "n_tasks": len(grouped),
        "n_repeats": len(repeats),
        "per_task": per_task,
        "mean_within_task_std": round(statistics.mean(item["std"] for item in per_task.values()), 4)
        if per_task
        else None,
        "exact_repeat_rate": round(
            sum(item["all_equal"] for item in per_task.values()) / len(per_task), 4
        )
        if per_task
        else None,
        "icc_2_1": icc_2_1(matrix),
        "icc_2_k": icc_2_k(matrix),
        "pairwise_qwk": pairwise_qwk(ratings),
        "caveat": (
            "Perfect repeat consistency on a deterministic endpoint is not semantic "
            "stability. Add prompt paraphrases and temperature variation separately."
        ),
    }
