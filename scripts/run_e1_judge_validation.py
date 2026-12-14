"""E1: compare an empathy judge with human ratings.

Examples:
    python scripts/run_e1_judge_validation.py --judge mock
    python scripts/run_e1_judge_validation.py --judge opencode --model <id> --provider opencode-go
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.annotation import read_annotations_jsonl  # noqa: E402
from tr_callqa.empathy.metrics import icc_2_1, quadratic_weighted_kappa  # noqa: E402
from tr_callqa.empathy.rubric import load_rubric  # noqa: E402
from tr_callqa.eval.calibration import expected_calibration_error  # noqa: E402
from tr_callqa.judge.local_llm import LocalLLMJudge  # noqa: E402
from tr_callqa.judge.mock import MockJudge  # noqa: E402
from tr_callqa.judge.opencode_decisions import OpenCodeDecisionsJudge  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.std() == 0.0 or b.std() == 0.0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _human_overall(rows: list[dict], rubric) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        scores = row["scores"]
        rubric.validate_scores(scores)
        overall = row.get("overall")
        if overall is None:
            overall = rubric.weighted_score(scores)
        grouped[row["task_id"]].append(float(overall))
    return {task_id: statistics.mean(values) for task_id, values in grouped.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "data" / "processed" / "annotation_tasks.jsonl",
    )
    parser.add_argument("--human", type=Path, default=None)
    parser.add_argument(
        "--rubric",
        type=Path,
        default=ROOT / "rubrics" / "empathy_v1.json",
    )
    parser.add_argument("--judge", choices=["mock", "opencode", "local"], default="mock")
    parser.add_argument("--provider", default="opencode-go")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--command", default="opencode")
    parser.add_argument("--api-base", default=None)
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:11434/v1/chat/completions",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "E1_judge",
    )
    args = parser.parse_args()

    rubric = load_rubric(args.rubric)
    tasks = _load_jsonl(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    if args.judge == "mock":
        judge = MockJudge()
    elif args.judge == "opencode":
        judge = OpenCodeDecisionsJudge(
            provider_id=args.provider,
            model_id=args.model,
            command=args.command,
            api_base=args.api_base,
        )
    else:
        judge = LocalLLMJudge(endpoint=args.endpoint, model=args.model)

    rows = []
    for task in tasks:
        result = judge.score(task, rubric)
        rows.append(
            {
                "task_id": result.task_id,
                "judge": result.judge,
                "overall": result.overall,
                "confidence": round(result.mean_confidence(), 4),
                "scores": {
                    name: {
                        "score": score.score,
                        "confidence": score.confidence,
                        "evidence": score.evidence,
                    }
                    for name, score in result.scores.items()
                },
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    scores_path = args.out / "judge_scores.jsonl"
    with scores_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics: dict = {
        "judge": rows[0]["judge"] if rows else args.judge,
        "n_tasks": len(rows),
        "mean_overall": _mean([row["overall"] for row in rows if row["overall"] is not None]),
    }

    if args.human:
        human = _human_overall(read_annotations_jsonl(args.human), rubric)
        paired = [
            (row, human[row["task_id"]])
            for row in rows
            if row["task_id"] in human and row["overall"] is not None
        ]
        judge_scores = [float(row["overall"]) for row, _ in paired]
        human_scores = [float(value) for _, value in paired]
        rounded_judge = [int(round(value)) for value in judge_scores]
        rounded_human = [int(round(value)) for value in human_scores]
        correct = [
            1 if abs(judge_value - human_value) <= 0.5 else 0
            for judge_value, human_value in zip(judge_scores, human_scores, strict=True)
        ]
        confidences = [float(row["confidence"]) for row, _ in paired]

        metrics.update(
            {
                "n_paired": len(paired),
                "mae": round(
                    float(np.mean(np.abs(np.asarray(judge_scores) - np.asarray(human_scores)))),
                    4,
                )
                if paired
                else None,
                "bias": round(
                    float(np.mean(np.asarray(judge_scores) - np.asarray(human_scores))),
                    4,
                )
                if paired
                else None,
                "qwk": round(quadratic_weighted_kappa(rounded_judge, rounded_human), 4)
                if len(paired) >= 2
                else None,
                "icc_2_1": round(
                    icc_2_1(
                        [
                            [judge_value, human_value]
                            for judge_value, human_value in zip(
                                judge_scores, human_scores, strict=True
                            )
                        ]
                    ),
                    4,
                )
                if len(paired) >= 2
                else None,
                "pearson": _pearson(judge_scores, human_scores),
                "ece_within_0_5": expected_calibration_error(correct, confidences)
                if paired
                else None,
                "coverage_at_confidence": {
                    threshold: round(
                        sum(1 for value in confidences if value >= threshold) / len(confidences),
                        4,
                    )
                    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9)
                }
                if paired
                else {},
            }
        )

    (args.out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
