"""Aggregate pair-judge rows: detection overall, by defect, and disagreement."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.eval.synthetic import summarize_synthetic  # noqa: E402


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _load(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def _pairs(rows: list[dict]) -> tuple[dict, dict]:
    by_pair_model: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    meta = {}
    for row in rows:
        key = (row["pair_id"], row["model"])
        by_pair_model[key][row["condition"]] = float(row["overall"])
        meta[row["pair_id"]] = {
            "defect": row.get("defect", ""),
            "scenario": row.get("scenario", ""),
        }
    return by_pair_model, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = _load(args.rows)
    by_pair_model, meta = _pairs(rows)
    models = sorted({row["model"] for row in rows})

    model_summary = {}
    by_defect: dict[str, dict[str, dict]] = {}
    for model in models:
        clean, defect, deltas = [], [], []
        defect_rows: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"deltas": [], "clean": [], "defect": []}
        )
        for (pair_id, candidate), conditions in by_pair_model.items():
            if candidate != model or "clean" not in conditions or "defect" not in conditions:
                continue
            c = conditions["clean"]
            d = conditions["defect"]
            clean.append(c)
            defect.append(d)
            deltas.append(c - d)
            bucket = defect_rows[meta[pair_id]["defect"]]
            bucket["deltas"].append(c - d)
            bucket["clean"].append(c)
            bucket["defect"].append(d)

        model_summary[model] = {
            "n_pairs": len(deltas),
            "mean_clean": _mean(clean),
            "mean_defect": _mean(defect),
            "mean_delta": _mean(deltas),
            "detection": f"{sum(delta > 0 for delta in deltas)}/{len(deltas)}",
        }
        by_defect[model] = {
            name: {
                "n_pairs": len(bucket["deltas"]),
                "mean_clean": _mean(bucket["clean"]),
                "mean_defect": _mean(bucket["defect"]),
                "mean_delta": _mean(bucket["deltas"]),
                "detection": (
                    f"{sum(delta > 0 for delta in bucket['deltas'])}/{len(bucket['deltas'])}"
                ),
            }
            for name, bucket in sorted(defect_rows.items())
        }

    summary = summarize_synthetic(rows)
    overlap = {
        "pairs_with_all_models_correct": 0,
        "pairs_with_no_model_correct": 0,
        "pairs_with_partial_detection": 0,
    }
    for pair_id in meta:
        votes = []
        for model in models:
            conditions = by_pair_model.get((pair_id, model), {})
            if "clean" in conditions and "defect" in conditions:
                votes.append(conditions["clean"] > conditions["defect"])
        if not votes:
            continue
        if all(votes):
            overlap["pairs_with_all_models_correct"] += 1
        elif any(votes):
            overlap["pairs_with_partial_detection"] += 1
        else:
            overlap["pairs_with_no_model_correct"] += 1

    per_pair = []
    for pair_id in sorted(meta):
        item = {
            "pair_id": pair_id,
            "defect": meta[pair_id]["defect"],
            "scenario": meta[pair_id]["scenario"],
        }
        for model in models:
            conditions = by_pair_model.get((pair_id, model), {})
            if "clean" in conditions and "defect" in conditions:
                item[model] = {
                    "clean": round(conditions["clean"], 4),
                    "defect": round(conditions["defect"], 4),
                    "delta": round(conditions["clean"] - conditions["defect"], 4),
                }
        per_pair.append(item)

    payload = {
        "label": "clean/defect pair judge comparison on full-call transcripts",
        "generated_at": "2026-12-14",
        "status": "synthetic_only_not_human_validation",
        "valid_for_inference": False,
        "source_rows": [str(path) for path in args.rows],
        "n_rows": len(rows),
        "n_pairs": len(meta),
        "models": model_summary,
        "by_defect": by_defect,
        "detection_overlap": overlap,
        "model_disagreement": summary["model_disagreement"],
        "per_pair": per_pair,
        "caveat": (
            "Synthetic injected-defect labels and model-to-model only. "
            "Full-dialogue transcripts; not human validation and not real-world performance."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: payload[k] for k in ("n_rows", "n_pairs", "models", "by_defect")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
