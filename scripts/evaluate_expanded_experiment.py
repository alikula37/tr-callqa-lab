"""Evaluate the expanded 120-pair decision-model + compliance experiment."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.rag.compliance import check_compliance, default_retriever  # noqa: E402

MODEL_LABELS = {
    "gemini": "Gemini Decision 1",
    "jev": "Jev 1.14",
}
DEFECT_LABELS = {
    "missing_empathy": "Empati eksikliği",
    "missing_verification": "Kimlik doğrulama yok",
    "wrong_policy": "Yanlış politika",
    "premature_close": "Erken kapatma",
    "overtalk": "Aşırı konuşma",
}


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def normalize_model(model: str) -> str | None:
    if "gemini-decision-1" in model:
        return "gemini"
    if "jev-1.14" in model:
        return "jev"
    return None


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    spread = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (round(max(0.0, centre - spread), 4), round(min(1.0, centre + spread), 4))


def detection(scores: dict[str, dict[str, float]], meta: dict, defects: dict[str, str]) -> dict:
    rows = []
    for pair in sorted(meta):
        clean = scores[pair]["clean"]
        defect = scores[pair]["defect"]
        rows.append(
            {
                "pair_id": pair,
                "defect": meta[pair]["defect"],
                "clean": round(clean, 4),
                "defect_score": round(defect, 4),
                "delta": round(clean - defect, 4),
                "correct": clean > defect,
            }
        )
    k = sum(item["correct"] for item in rows)
    n = len(rows)
    dev = [item for item in rows if int(item["pair_id"].split("_")[-1]) < n // 2]
    test = [item for item in rows if int(item["pair_id"].split("_")[-1]) >= n // 2]
    by_defect = defaultdict(lambda: {"detected": 0, "total": 0})
    for item in rows:
        bucket = by_defect[item["defect"]]
        bucket["total"] += 1
        bucket["detected"] += int(item["correct"])
    return {
        "n_pairs": n,
        "detected": k,
        "detection_rate": round(k / n, 4),
        "wilson_95": wilson(k, n),
        "mean_clean": mean([item["clean"] for item in rows]),
        "mean_defect": mean([item["defect_score"] for item in rows]),
        "mean_delta": mean([item["delta"] for item in rows]),
        "dev_detected": sum(item["correct"] for item in dev),
        "test_detected": sum(item["correct"] for item in test),
        "missed_pairs": [item["pair_id"] for item in rows if not item["correct"]],
        "by_defect": {
            defect: {
                "label": DEFECT_LABELS.get(defect, defect),
                "detected": values["detected"],
                "total": values["total"],
                "rate": round(values["detected"] / values["total"], 4),
            }
            for defect, values in sorted(by_defect.items())
        },
    }


def load_scores(
    pairs: list[dict],
    gemini_rows: list[dict],
    jev_rows: list[dict],
) -> tuple[dict, dict, dict]:
    meta = {}
    overall: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in gemini_rows + jev_rows:
        model = normalize_model(row["model"])
        if model is None:
            continue
        pair = row["pair_id"]
        meta[pair] = {
            "defect": row.get("defect", ""),
            "scenario": row.get("scenario", ""),
        }
        overall[pair][row["condition"]][model] = float(row["overall"])
    expected = {row["pair_id"] for row in pairs}
    if set(meta) != expected:
        missing = sorted(expected - set(meta))
        extra = sorted(set(meta) - expected)
        raise SystemExit(f"row/pair mismatch: missing={missing[:5]} extra={extra[:5]}")
    return overall, meta, {pair: sorted(values) for pair, values in overall.items()}


def score_pair(
    overall: dict,
    meta: dict,
    model_scores: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    return {
        pair: {
            "clean": statistics.mean(
                model_scores[pair][condition] for condition in model_scores[pair]
            ),
            "defect": statistics.mean(
                model_scores[pair][condition] for condition in model_scores[pair]
            ),
        }
        for pair in sorted(meta)
    }


def ensemble_scores(overall: dict, meta: dict) -> dict[str, dict[str, float]]:
    scores = {}
    for pair in sorted(meta):
        for condition in ("clean", "defect"):
            scores.setdefault(pair, {})[condition] = statistics.mean(
                overall[pair][condition][model] for model in ("gemini", "jev")
            )
    return scores


def compliance_signals(pairs: list[dict]) -> dict[str, dict]:
    retriever = default_retriever()
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in pairs:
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
            "defect_flags": defect["flags"],
        }
    return signals


def union(result: dict, signals: dict) -> dict:
    missed = [pair for pair in result["missed_pairs"] if not signals[pair]["signal"]]
    return {
        "detected": result["n_pairs"] - len(missed),
        "n_pairs": result["n_pairs"],
        "detection_rate": round((result["n_pairs"] - len(missed)) / result["n_pairs"], 4),
        "wilson_95": wilson(result["n_pairs"] - len(missed), result["n_pairs"]),
        "missed_pairs": missed,
        "clean_flagged": sum(int(item["clean_flagged"]) for item in signals.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "data" / "processed" / "synthetic_pairs_v2" / "pairs.jsonl",
    )
    parser.add_argument(
        "--gemini-rows",
        type=Path,
        default=ROOT / "results" / "pair_judge" / "expanded_gemini_120.rows.jsonl",
    )
    parser.add_argument(
        "--jev-rows",
        type=Path,
        default=ROOT / "results" / "pair_judge" / "expanded_jev_120.rows.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS / "expanded_decision_120pairs_v0.1.7.json",
    )
    args = parser.parse_args()

    pairs = load_rows(args.pairs)
    n_pairs = len({row["pair_id"] for row in pairs})
    gemini_rows = load_rows(args.gemini_rows)
    jev_rows = load_rows(args.jev_rows)
    overall, meta, _ = load_scores(pairs, gemini_rows, jev_rows)

    single = {}
    for model in ("gemini", "jev"):
        scores = {
            pair: {
                "clean": overall[pair]["clean"][model],
                "defect": overall[pair]["defect"][model],
            }
            for pair in sorted(meta)
        }
        single[model] = detection(scores, meta, DEFECT_LABELS)

    mean_scores = ensemble_scores(overall, meta)
    mean_result = detection(mean_scores, meta, DEFECT_LABELS)

    signals = compliance_signals(pairs)
    comp_detected = sum(int(item["signal"]) for item in signals.values())
    comp_set = {pair for pair, item in signals.items() if item["signal"]}
    mean_correct = set(meta) - set(mean_result["missed_pairs"])
    coverage_overlap = {
        "both": len(mean_correct & comp_set),
        "judge_only": len(mean_correct - comp_set),
        "compliance_only": len(comp_set - mean_correct),
        "neither": len(set(meta) - mean_correct - comp_set),
    }
    comp_by_defect = defaultdict(lambda: {"detected": 0, "total": 0})
    for pair, signal in signals.items():
        bucket = comp_by_defect[meta[pair]["defect"]]
        bucket["total"] += 1
        bucket["detected"] += int(signal["signal"])
    compliance = {
        "detected": comp_detected,
        "n_pairs": n_pairs,
        "detection_rate": round(comp_detected / n_pairs, 4),
        "wilson_95": wilson(comp_detected, n_pairs),
        "clean_flagged": sum(int(item["clean_flagged"]) for item in signals.values()),
        "defect_flagged": sum(int(item["defect_flagged"]) for item in signals.values()),
        "by_defect": {
            defect: {
                "label": DEFECT_LABELS.get(defect, defect),
                "detected": values["detected"],
                "total": values["total"],
                "rate": round(values["detected"] / values["total"], 4),
            }
            for defect, values in sorted(comp_by_defect.items())
        },
    }

    # 2-model and 3-signal votes.
    judge_votes = {}
    for pair in sorted(meta):
        judge_votes[pair] = {
            "gemini": overall[pair]["clean"]["gemini"] > overall[pair]["defect"]["gemini"],
            "jev": overall[pair]["clean"]["jev"] > overall[pair]["defect"]["jev"],
            "compliance": signals[pair]["signal"],
        }
    judge_majority = [pair for pair, v in judge_votes.items() if v["gemini"] and v["jev"]]
    judge_any = [pair for pair, v in judge_votes.items() if v["gemini"] or v["jev"]]
    system_majority = [pair for pair, v in judge_votes.items() if sum(v.values()) >= 2]
    system_any = [pair for pair, v in judge_votes.items() if sum(v.values()) >= 1]
    system_consensus = [pair for pair, v in judge_votes.items() if all(v.values())]
    system_split = [pair for pair, v in judge_votes.items() if 0 < sum(v.values()) < 3]
    system_all_miss = [pair for pair, v in judge_votes.items() if sum(v.values()) == 0]

    payload = {
        "label": "expanded 120-pair synthetic decision + compliance experiment",
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "synthetic_only_not_human_validation",
        "valid_for_inference": False,
        "n_pairs": n_pairs,
        "n_calls": n_pairs * 2,
        "seed": 2026,
        "single_models": single,
        "mean_gemini_jev": mean_result,
        "coverage_overlap": coverage_overlap,
        "compliance": compliance,
        "with_compliance": {
            "mean_plus_compliance": union(mean_result, signals),
            "gemini_plus_compliance": union(single["gemini"], signals),
            "jev_plus_compliance": union(single["jev"], signals),
        },
        "votes": {
            "judge_majority_2_of_2": {
                "detected": len(judge_majority),
                "n_pairs": n_pairs,
                "rate": round(len(judge_majority) / n_pairs, 4),
                "wilson_95": wilson(len(judge_majority), n_pairs),
            },
            "judge_any": {
                "detected": len(judge_any),
                "n_pairs": n_pairs,
                "rate": round(len(judge_any) / n_pairs, 4),
                "wilson_95": wilson(len(judge_any), n_pairs),
            },
            "system_majority_2_of_3": {
                "detected": len(system_majority),
                "n_pairs": n_pairs,
                "rate": round(len(system_majority) / n_pairs, 4),
                "wilson_95": wilson(len(system_majority), n_pairs),
            },
            "system_any": {
                "detected": len(system_any),
                "n_pairs": n_pairs,
                "rate": round(len(system_any) / n_pairs, 4),
                "wilson_95": wilson(len(system_any), n_pairs),
            },
            "system_consensus": {
                "all_three_detect": len(system_consensus),
                "split": len(system_split),
                "all_three_miss": len(system_all_miss),
                "coverage_auto": round(len(system_consensus) / n_pairs, 4),
                "review_rate": round(len(system_split) / n_pairs, 4),
            },
        },
        "paired_errors": {
            "both_judges_miss": sorted(
                pair for pair, v in judge_votes.items() if not v["gemini"] and not v["jev"]
            ),
            "gemini_only_miss": sorted(
                pair for pair, v in judge_votes.items() if not v["gemini"] and v["jev"]
            ),
            "jev_only_miss": sorted(
                pair for pair, v in judge_votes.items() if v["gemini"] and not v["jev"]
            ),
        },
        "method": {
            "mean": "mean of Gemini and Jev overall scores per task",
            "compliance": "rule-based checker on the same pair calls",
            "dev_test": "first 60 / last 60 pairs",
        },
        "caveat": (
            "Synthetic injected-defect pairs only. Compliance rules and defects share "
            "the same generator; 0 clean flags is not a real clean-only false-positive "
            "estimate. Not human validation and not real-world performance."
        ),
    }
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "single": {
                    key: {
                        "detected": value["detected"],
                        "rate": value["detection_rate"],
                        "wilson": value["wilson_95"],
                        "delta": value["mean_delta"],
                    }
                    for key, value in single.items()
                },
                "mean": {
                    "detected": mean_result["detected"],
                    "rate": mean_result["detection_rate"],
                    "wilson": mean_result["wilson_95"],
                },
                "compliance": {
                    "detected": compliance["detected"],
                    "clean_flagged": compliance["clean_flagged"],
                    "by_defect": compliance["by_defect"],
                },
                "with_compliance": payload["with_compliance"],
                "coverage_overlap": coverage_overlap,
                "votes": payload["votes"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
