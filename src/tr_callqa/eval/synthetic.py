"""Synthetic-ground-truth evaluation for judge sanity checks."""

from __future__ import annotations

import statistics
from collections import defaultdict


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def pairwise_detection(rows: list[dict]) -> list[dict]:
    """Compare clean vs injected-defect scores for each (pair, model)."""
    grouped: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        grouped[row["pair_id"]][row["model"]][row["condition"]] = float(row["overall"])

    results = []
    for pair_id, models in grouped.items():
        for model, conditions in models.items():
            if "clean" not in conditions or "defect" not in conditions:
                continue
            delta = conditions["clean"] - conditions["defect"]
            results.append(
                {
                    "pair_id": pair_id,
                    "model": model,
                    "clean": round(conditions["clean"], 4),
                    "defect": round(conditions["defect"], 4),
                    "delta": round(delta, 4),
                    "correct": delta > 0,
                }
            )
    return results


def summarize_synthetic(rows: list[dict]) -> dict:
    detections = pairwise_detection(rows)
    by_condition: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_condition[row["model"]][row["condition"]].append(float(row["overall"]))

    condition_summary = {
        model: {
            condition: {
                "n": len(values),
                "mean_overall": _mean(values),
            }
            for condition, values in conditions.items()
        }
        for model, conditions in by_condition.items()
    }

    # Model-to-model disagreement on the same task/condition.
    pair_scores: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        pair_scores[(row["pair_id"], row["condition"])][row["model"]] = float(row["overall"])
    differences = []
    for scores in pair_scores.values():
        values = list(scores.values())
        if len(values) >= 2:
            differences.append(max(values) - min(values))

    by_model_delta = {}
    for model in by_condition:
        clean = [item["clean"] for item in detections if item["model"] == model]
        defect = [item["defect"] for item in detections if item["model"] == model]
        by_model_delta[model] = {
            "mean_clean": _mean(clean),
            "mean_defect": _mean(defect),
            "mean_delta": _mean([item["delta"] for item in detections if item["model"] == model]),
        }

    return {
        "n_rows": len(rows),
        "n_pairs": len({row["pair_id"] for row in rows}),
        "n_models": len(by_condition),
        "detections": detections,
        "detection_rate": round(sum(item["correct"] for item in detections) / len(detections), 4)
        if detections
        else None,
        "condition_summary": condition_summary,
        "by_model_delta": by_model_delta,
        "model_disagreement": {
            "mean_abs_difference": _mean(differences),
            "max_abs_difference": round(max(differences), 4) if differences else None,
        },
        "caveat": (
            "Synthetic injected-defect labels and model-to-model only. "
            "Not human validation and not real-world performance."
        ),
    }
