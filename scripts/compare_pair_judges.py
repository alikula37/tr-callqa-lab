"""Compare pair judges on tasks shared by every model."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3:
        return None
    mean_left = statistics.mean(left)
    mean_right = statistics.mean(right)
    cov = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right, strict=True))
    var_left = sum((a - mean_left) ** 2 for a in left)
    var_right = sum((b - mean_right) ** 2 for b in right)
    if var_left == 0 or var_right == 0:
        return None
    return round(cov / (var_left**0.5 * var_right**0.5), 4)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        average = (index + end) / 2 + 1
        for position in range(index, end + 1):
            ranks[order[position]] = average
        index = end + 1
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    return _pearson(_ranks(left), _ranks(right))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = _load(args.rows)
    models = sorted({row["model"] for row in rows})
    by_task = {model: {} for model in models}
    meta = {}
    for row in rows:
        by_task[row["model"]][row["task_id"]] = float(row["overall"])
        meta[row["task_id"]] = {
            "pair_id": row["pair_id"],
            "condition": row["condition"],
            "defect": row.get("defect", ""),
        }

    shared_tasks = sorted(set.intersection(*(set(values) for values in by_task.values())))
    shared_pairs = sorted({meta[task]["pair_id"] for task in shared_tasks})
    usable_pairs = [
        pair
        for pair in shared_pairs
        if f"{pair}_clean" in shared_tasks and f"{pair}_defect" in shared_tasks
    ]

    model_summary = {}
    deltas = {}
    for model in models:
        pairs = []
        for pair in usable_pairs:
            clean = by_task[model][f"{pair}_clean"]
            defect = by_task[model][f"{pair}_defect"]
            pairs.append((clean, defect))
        model_deltas = [clean - defect for clean, defect in pairs]
        deltas[model] = model_deltas
        model_summary[model] = {
            "n_pairs": len(pairs),
            "mean_clean": _mean([clean for clean, _ in pairs]),
            "mean_defect": _mean([defect for _, defect in pairs]),
            "mean_delta": _mean(model_deltas),
            "detection": f"{sum(delta > 0 for delta in model_deltas)}/{len(model_deltas)}",
        }

    local_models = [model for model in models if model.startswith("local:")]
    decision_models = [model for model in models if not model.startswith("local:")]
    local_vs_decision = {}
    for local in local_models:
        for decision in decision_models:
            local_scores = [by_task[local][task] for task in shared_tasks]
            decision_scores = [by_task[decision][task] for task in shared_tasks]
            local_vs_decision[f"{local} vs {decision}"] = {
                "mean_abs_difference": _mean(
                    [
                        abs(left - right)
                        for left, right in zip(local_scores, decision_scores, strict=True)
                    ]
                ),
                "spearman": _spearman(local_scores, decision_scores),
            }

    overlap = {"pairs_with_all_models_correct": 0, "pairs_with_no_model_correct": 0}
    for index, _ in enumerate(usable_pairs):
        votes = [deltas[model][index] > 0 for model in models]
        if all(votes):
            overlap["pairs_with_all_models_correct"] += 1
        elif not any(votes):
            overlap["pairs_with_no_model_correct"] += 1
    overlap["pairs_with_partial_detection"] = (
        len(usable_pairs)
        - overlap["pairs_with_all_models_correct"]
        - overlap["pairs_with_no_model_correct"]
    )

    payload = {
        "label": "pair judges compared on shared tasks",
        "generated_at": "2026-12-14",
        "status": "synthetic_only_not_human_validation",
        "valid_for_inference": False,
        "source_rows": [str(path) for path in args.rows],
        "n_shared_tasks": len(shared_tasks),
        "n_shared_pairs": len(usable_pairs),
        "models": model_summary,
        "local_vs_decision": local_vs_decision,
        "detection_overlap": overlap,
        "caveat": "Synthetic injected-defect labels only. Not human validation.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
