"""Compare judge scores across prompt variants on shared tasks."""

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


def _spearman(left: list[float], right: list[float]) -> float | None:
    return _pearson(_ranks(left), _ranks(right))


def _by_model(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        out[row["model"]][row["task_id"]] = row
    return out


def _detection(rows: dict[str, dict]) -> tuple[int, int]:
    pairs: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows.values():
        pairs[row["pair_id"]][row["condition"]] = float(row["overall"])
    complete = [
        conditions
        for conditions in pairs.values()
        if "clean" in conditions and "defect" in conditions
    ]
    correct = sum(1 for conditions in complete if conditions["clean"] > conditions["defect"])
    return correct, len(complete)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Repeat for each variant.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    default_rows = _by_model(_load(args.default))
    results = {}
    for spec in args.variant:
        if "=" not in spec:
            raise SystemExit(f"expected NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        variant_rows = _by_model(_load([Path(path)]))
        per_model = {}
        for model, variant_tasks in variant_rows.items():
            if model not in default_rows:
                continue
            shared = sorted(set(variant_tasks) & set(default_rows[model]))
            default_scores = [float(default_rows[model][task]["overall"]) for task in shared]
            variant_scores = [float(variant_tasks[task]["overall"]) for task in shared]
            differences = [
                abs(left - right)
                for left, right in zip(default_scores, variant_scores, strict=True)
            ]
            default_detected, n_pairs = _detection(
                {task: default_rows[model][task] for task in shared}
            )
            variant_detected, _ = _detection({task: variant_tasks[task] for task in shared})
            per_model[model] = {
                "n_tasks": len(shared),
                "n_pairs": n_pairs,
                "mean_abs_difference": _mean(differences),
                "max_abs_difference": round(max(differences), 4) if differences else None,
                "exact_match_rate": round(
                    sum(
                        1
                        for left, right in zip(default_scores, variant_scores, strict=True)
                        if left == right
                    )
                    / len(shared),
                    4,
                )
                if shared
                else None,
                "mean_score_shift": _mean(
                    [
                        right - left
                        for left, right in zip(default_scores, variant_scores, strict=True)
                    ]
                ),
                "spearman": _spearman(default_scores, variant_scores),
                "default_detection": f"{default_detected}/{n_pairs}",
                "variant_detection": f"{variant_detected}/{n_pairs}",
            }
        results[name] = per_model

    payload = {
        "label": "prompt-variant semantic stability",
        "generated_at": "2026-12-14",
        "status": "synthetic_only_not_human_validation",
        "valid_for_inference": False,
        "source_rows": {
            "default": [str(path) for path in args.default],
            "variants": args.variant,
        },
        "results": results,
        "caveat": (
            "Prompt-variant sensitivity is not human validity and not a full semantic "
            "stability guarantee."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
