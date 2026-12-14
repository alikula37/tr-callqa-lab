"""Evaluate hybrid ensembles of the three judges on the 40 synthetic pairs."""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
PAIRS_PATH = ROOT / "data" / "processed" / "synthetic_pairs_v1" / "pairs.jsonl"
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.rag.compliance import check_compliance, default_retriever  # noqa: E402

MODEL_KEYS = ["local", "gemini", "jev"]
MODEL_LABELS = {
    "local": "Yerel Qwen3.5-4B",
    "gemini": "Gemini Decision 1",
    "jev": "Jev 1.14",
}
DIMENSIONS = [
    "emotion_recognition",
    "validation",
    "compassionate_tone",
    "actionable_care",
    "personalization",
    "honesty_boundaries",
    "repair",
    "cultural_appropriateness",
]


def load_rows(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (RESULTS / name).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def normalize_model(model: str) -> str | None:
    if model.startswith("local:"):
        return "local"
    if "gemini-decision-1" in model:
        return "gemini"
    if "jev-1.14" in model:
        return "jev"
    return None


def build_scores() -> tuple[dict, dict, dict]:
    rows = load_rows("pair_judge_local_40pairs_v0.1.5_rows.jsonl")
    rows += load_rows("pair_judge_decision_v0.1.3_rows.jsonl")
    overall: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    dims: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    meta: dict[str, dict] = {}
    for row in rows:
        model = normalize_model(row["model"])
        if model is None:
            continue
        pair = row["pair_id"]
        condition = row["condition"]
        overall[pair][condition][model] = float(row["overall"])
        dims[pair][condition][model] = {
            name: float(value) for name, value in row.get("scores", {}).items()
        }
        meta[pair] = {
            "scenario": row.get("scenario", ""),
            "defect": row.get("defect", ""),
        }
    return overall, dims, meta


def rubric_weights() -> dict[str, float]:
    rubric = json.loads((ROOT / "rubrics" / "empathy_v1.json").read_text(encoding="utf-8"))
    return {item["id"]: float(item["weight"]) for item in rubric["dimensions"]}


def compliance_signals() -> dict[str, dict]:
    if not PAIRS_PATH.exists():
        raise FileNotFoundError(
            f"{PAIRS_PATH} is missing; run "
            "scripts/generate_synthetic_pairs.py --n-pairs 40 --seed 14"
        )
    rows = [
        json.loads(line)
        for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retriever = default_retriever()
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        turns = row.get("turns", [])
        agent = " ".join(turn["text"] for turn in turns if turn.get("role") == "agent")
        customer = " ".join(turn["text"] for turn in turns if turn.get("role") == "customer")
        report = check_compliance(agent, retriever, context=customer)
        by_pair[row["pair_id"]][row["condition"]] = {
            "review": report.review_required,
            "flags": [flag.code for flag in report.flags],
        }

    signals = {}
    for pair, conditions in sorted(by_pair.items()):
        clean = conditions["clean"]
        defect = conditions["defect"]
        signals[pair] = {
            "signal": bool(defect["review"] and not clean["review"]),
            "clean_flagged": bool(clean["review"]),
            "defect_flagged": bool(defect["review"]),
            "clean_flags": clean["flags"],
            "defect_flags": defect["flags"],
        }
    return signals


def compliance_by_defect(signals: dict[str, dict], meta: dict) -> dict:
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"detected": 0, "total": 0})
    for pair, signal in signals.items():
        defect = meta[pair]["defect"]
        out[defect]["total"] += 1
        out[defect]["detected"] += int(signal["signal"])
    return dict(out)


def union_with_compliance(result: dict, signals: dict[str, dict]) -> dict:
    missed = [pair for pair in result["missed_pairs"] if not signals[pair]["signal"]]
    return {
        "detected": result["n_pairs"] - len(missed),
        "n_pairs": result["n_pairs"],
        "detection_rate": round((result["n_pairs"] - len(missed)) / result["n_pairs"], 4),
        "missed_pairs": missed,
        "clean_flagged": sum(int(item["clean_flagged"]) for item in signals.values()),
    }


def weighted_overall(dimension_scores: dict[str, float], weights: dict[str, float]) -> float:
    return sum(dimension_scores[name] * weights[name] for name in DIMENSIONS)


def score_ensemble(
    overall: dict,
    dims: dict,
    meta: dict,
    *,
    kind: str,
    models: list[str] | None = None,
    weights: dict[str, float] | None = None,
    dim_route: tuple[str, ...] = (),
) -> dict[str, dict]:
    weights_by_dim = rubric_weights()
    pairs = sorted(meta)
    scores: dict[str, dict] = {}
    for pair in pairs:
        scores[pair] = {}
        for condition in ("clean", "defect"):
            available = overall[pair][condition]
            model_scores = [available[m] for m in (models or MODEL_KEYS)]
            if kind == "mean":
                score = statistics.mean(model_scores)
            elif kind == "median":
                score = statistics.median(model_scores)
            elif kind == "weighted":
                score = sum(available[m] * weights[m] for m in MODEL_KEYS)
            elif kind == "dim_mean":
                per_dim = {
                    dim: statistics.mean(dims[pair][condition][m].get(dim, 0.0) for m in MODEL_KEYS)
                    for dim in DIMENSIONS
                }
                score = weighted_overall(per_dim, weights_by_dim)
            elif kind == "dim_route":
                per_dim = {}
                for dim in DIMENSIONS:
                    if dim in dim_route:
                        per_dim[dim] = statistics.mean(
                            dims[pair][condition][m].get(dim, 0.0) for m in ("gemini", "jev")
                        )
                    else:
                        per_dim[dim] = dims[pair][condition]["local"].get(dim, 0.0)
                score = weighted_overall(per_dim, weights_by_dim)
            elif kind == "z_mean":
                # Filled after per-model normalization; placeholder.
                score = 0.0
            else:
                raise ValueError(kind)
            scores[pair][condition] = score
    if kind == "z_mean":
        all_values = {
            model: [
                overall[pair][condition][model]
                for pair in pairs
                for condition in ("clean", "defect")
            ]
            for model in MODEL_KEYS
        }
        stats = {
            model: (statistics.mean(values), statistics.pstdev(values))
            for model, values in all_values.items()
        }
        for pair in pairs:
            for condition in ("clean", "defect"):
                scores[pair][condition] = statistics.mean(
                    (overall[pair][condition][m] - stats[m][0]) / stats[m][1] for m in MODEL_KEYS
                )
    return scores


def evaluate_scores(scores: dict[str, dict], meta: dict) -> dict:
    pairs = sorted(meta)
    detections = []
    for pair in pairs:
        clean = scores[pair]["clean"]
        defect = scores[pair]["defect"]
        detections.append(
            {
                "pair_id": pair,
                "defect": meta[pair]["defect"],
                "clean": round(clean, 4),
                "defect_score": round(defect, 4),
                "delta": round(clean - defect, 4),
                "correct": clean > defect,
            }
        )
    dev = [item for item in detections if int(item["pair_id"].split("_")[-1]) < 20]
    test = [item for item in detections if int(item["pair_id"].split("_")[-1]) >= 20]
    return {
        "n_pairs": len(detections),
        "detected": sum(item["correct"] for item in detections),
        "detection_rate": round(sum(item["correct"] for item in detections) / len(detections), 4),
        "mean_clean": round(statistics.mean(item["clean"] for item in detections), 4),
        "mean_defect": round(statistics.mean(item["defect_score"] for item in detections), 4),
        "mean_delta": round(statistics.mean(item["delta"] for item in detections), 4),
        "dev_detected": sum(item["correct"] for item in dev),
        "test_detected": sum(item["correct"] for item in test),
        "missed_pairs": [item["pair_id"] for item in detections if not item["correct"]],
    }


def main() -> int:
    overall, dims, meta = build_scores()
    pairs = sorted(meta)
    weights = rubric_weights()

    hybrids = {
        "mean_all": evaluate_scores(score_ensemble(overall, dims, meta, kind="mean"), meta),
        "median_all": evaluate_scores(score_ensemble(overall, dims, meta, kind="median"), meta),
        "weighted_decision": evaluate_scores(
            score_ensemble(
                overall,
                dims,
                meta,
                kind="weighted",
                weights={"local": 0.2, "gemini": 0.4, "jev": 0.4},
            ),
            meta,
        ),
        "local_gemini": evaluate_scores(
            score_ensemble(overall, dims, meta, kind="mean", models=["local", "gemini"]),
            meta,
        ),
        "local_jev": evaluate_scores(
            score_ensemble(overall, dims, meta, kind="mean", models=["local", "jev"]),
            meta,
        ),
        "gemini_jev": evaluate_scores(
            score_ensemble(overall, dims, meta, kind="mean", models=["gemini", "jev"]),
            meta,
        ),
        "dim_mean": evaluate_scores(score_ensemble(overall, dims, meta, kind="dim_mean"), meta),
        "dim_policy_decision": evaluate_scores(
            score_ensemble(
                overall,
                dims,
                meta,
                kind="dim_route",
                dim_route=("honesty_boundaries",),
            ),
            meta,
        ),
        "dim_policy_action": evaluate_scores(
            score_ensemble(
                overall,
                dims,
                meta,
                kind="dim_route",
                dim_route=("honesty_boundaries", "actionable_care"),
            ),
            meta,
        ),
        "z_mean": evaluate_scores(score_ensemble(overall, dims, meta, kind="z_mean"), meta),
    }

    votes = {}
    for pair in pairs:
        pair_votes = [
            overall[pair]["clean"][model] > overall[pair]["defect"][model] for model in MODEL_KEYS
        ]
        votes[pair] = {
            "votes": sum(pair_votes),
            "detected": pair_votes,
        }

    majority_missed = [pair for pair in pairs if votes[pair]["votes"] < 2]
    any_missed = [pair for pair in pairs if votes[pair]["votes"] < 1]
    consensus_detect = [pair for pair in pairs if votes[pair]["votes"] == 3]
    split = [pair for pair in pairs if 0 < votes[pair]["votes"] < 3]
    all_miss = [pair for pair in pairs if votes[pair]["votes"] == 0]

    vote_summary = {
        "majority": {
            "rule": "en az 2/3 model tespit ederse",
            "detected": len(pairs) - len(majority_missed),
            "n_pairs": len(pairs),
            "detection_rate": round((len(pairs) - len(majority_missed)) / len(pairs), 4),
            "missed_pairs": majority_missed,
        },
        "any": {
            "rule": "en az 1/3 model tespit ederse (insan triyajı için üst sınır)",
            "detected": len(pairs) - len(any_missed),
            "n_pairs": len(pairs),
            "detection_rate": round((len(pairs) - len(any_missed)) / len(pairs), 4),
            "missed_pairs": any_missed,
        },
        "consensus": {
            "all_three_detect": len(consensus_detect),
            "split": len(split),
            "all_three_miss": len(all_miss),
            "coverage_auto": round(len(consensus_detect) / len(pairs), 4),
            "review_rate": round(len(split) / len(pairs), 4),
            "split_pairs": split,
        },
    }

    # Single-model baselines from the same rows.
    single = {}
    for model in MODEL_KEYS:
        scores = {
            pair: {condition: overall[pair][condition][model] for condition in ("clean", "defect")}
            for pair in pairs
        }
        single[model] = evaluate_scores(scores, meta)

    # Per-model missed pairs and how the mean ensemble covers them.
    mean_missed = set(hybrids["mean_all"]["missed_pairs"])
    coverage = {}
    for model in MODEL_KEYS:
        missed = set(single[model]["missed_pairs"])
        coverage[model] = {
            "missed": sorted(missed),
            "covered_by_mean": sorted(missed - mean_missed),
            "still_missed_by_mean": sorted(missed & mean_missed),
        }

    signals = compliance_signals()
    compliance_detected = sum(int(item["signal"]) for item in signals.values())
    compliance_summary = {
        "n_pairs": len(pairs),
        "detected": compliance_detected,
        "detection_rate": round(compliance_detected / len(pairs), 4),
        "clean_flagged": sum(int(item["clean_flagged"]) for item in signals.values()),
        "defect_flagged": sum(int(item["defect_flagged"]) for item in signals.values()),
        "by_defect": compliance_by_defect(signals, meta),
        "missed_pairs": [pair for pair in pairs if not signals[pair]["signal"]],
    }
    union_hybrids = {
        "compliance_only": {
            "detected": compliance_detected,
            "n_pairs": len(pairs),
            "detection_rate": round(compliance_detected / len(pairs), 4),
            "missed_pairs": compliance_summary["missed_pairs"],
            "clean_flagged": compliance_summary["clean_flagged"],
        },
        "mean_plus_compliance": union_with_compliance(hybrids["mean_all"], signals),
        "gemini_plus_compliance": union_with_compliance(single["gemini"], signals),
        "jev_plus_compliance": union_with_compliance(single["jev"], signals),
        "local_plus_compliance": union_with_compliance(single["local"], signals),
    }

    payload = {
        "label": "hybrid judge ensembles on 40 synthetic clean/defect pairs",
        "generated_at": "2026-12-14",
        "status": "synthetic_only_not_human_validation",
        "valid_for_inference": False,
        "n_pairs": len(pairs),
        "single_models": single,
        "hybrids": hybrids,
        "votes": vote_summary,
        "coverage": coverage,
        "compliance": compliance_summary,
        "hybrids_with_compliance": union_hybrids,
        "method": {
            "primary": "mean of the three overall scores per task",
            "vote": "pair-level clean>defect direction per model",
            "dev_test": "pairs 0-19 / 20-39; fixed strategies, no tuning",
            "weights": {
                "weighted_decision": {"local": 0.2, "gemini": 0.4, "jev": 0.4},
                "rubric": weights,
            },
        },
        "caveat": (
            "Synthetic injected-defect pairs only. No clean-only false-positive test; "
            "any-model triage is a coverage ceiling, not a deployable score. "
            "Not human validation and not real-world performance."
        ),
    }
    out = RESULTS / "hybrid_judges_v0.1.6.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "single": {
                    key: {
                        "detected": value["detected"],
                        "delta": value["mean_delta"],
                    }
                    for key, value in single.items()
                },
                "hybrids": {
                    key: {
                        "detected": value["detected"],
                        "detection_rate": value["detection_rate"],
                        "delta": value["mean_delta"],
                        "dev": value["dev_detected"],
                        "test": value["test_detected"],
                        "missed": value["missed_pairs"],
                    }
                    for key, value in hybrids.items()
                },
                "votes": vote_summary,
                "coverage": coverage,
                "compliance": {
                    "detected": compliance_summary["detected"],
                    "clean_flagged": compliance_summary["clean_flagged"],
                    "by_defect": compliance_summary["by_defect"],
                },
                "with_compliance": union_hybrids,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
