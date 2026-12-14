"""E1: compare an empathy judge with human ratings.

The mock judge is a plumbing check, not evidence. The metrics file carries an
explicit status and `valid_for_inference` flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.annotation import read_annotations_jsonl  # noqa: E402
from tr_callqa.empathy.metrics import (  # noqa: E402
    concordance_correlation_coefficient,
    icc_2_k,
    quadratic_weighted_kappa,
)
from tr_callqa.empathy.rubric import load_rubric  # noqa: E402
from tr_callqa.eval.calibration import (  # noqa: E402
    brier_score,
    calibration_slope_intercept,
    expected_calibration_error,
)
from tr_callqa.eval.registry import (  # noqa: E402
    add_sample,
    connect,
    create_run,
    init_db,
    log_judge_score,
    log_metric,
)
from tr_callqa.judge.local_llm import LocalLLMJudge  # noqa: E402
from tr_callqa.judge.mock import MockJudge  # noqa: E402
from tr_callqa.judge.opencode_decisions import OpenCodeDecisionsJudge  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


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


def _human_by_rater(rows: list[dict], rubric) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = {}
    for row in rows:
        scores = row.get("scores", {})
        missing = row.get("missing", {})
        rubric.validate_scores(scores, missing)
        overall = row.get("overall")
        if overall is None:
            overall = rubric.weighted_score(scores, missing)
        task = grouped.setdefault(row["task_id"], {})
        if row["rater_id"] in task:
            raise ValueError(f"duplicate annotation for {row['task_id']} / {row['rater_id']}")
        task[row["rater_id"]] = float(overall)
    return grouped


def _human_reliability(human: dict[str, dict[str, float]]) -> tuple[float | None, int]:
    rater_ids = sorted({rater for task in human.values() for rater in task})
    if len(rater_ids) < 2:
        return None, 0
    task_ids = sorted(human)
    matrix = [
        [human[task_id].get(rater, float("nan")) for rater in rater_ids] for task_id in task_ids
    ]
    return icc_2_k(matrix), min(len(task) for task in human.values())


def _qwk_over_raters(
    rows: list[dict],
    human: dict[str, dict[str, float]],
) -> tuple[list[dict], float | None]:
    by_task = {row["task_id"]: row for row in rows}
    rater_ids = sorted({rater for task in human.values() for rater in task})
    pairs = []
    for rater in rater_ids:
        judge_values = []
        human_values = []
        for task_id, raters in human.items():
            if rater not in raters or task_id not in by_task:
                continue
            if by_task[task_id]["overall"] is None:
                continue
            judge_values.append(float(by_task[task_id]["overall"]))
            human_values.append(raters[rater])
        if len(judge_values) < 2:
            continue
        value = quadratic_weighted_kappa(judge_values, human_values)
        pairs.append({"rater": rater, "n": len(judge_values), "qwk": value})
    valid = [pair["qwk"] for pair in pairs if pair["qwk"] is not None]
    return pairs, _mean([float(value) for value in valid])


def _coverage(confidences: list[float], correct: list[int]) -> dict:
    out = {}
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        accepted = [index for index, value in enumerate(confidences) if value >= threshold]
        coverage = len(accepted) / len(confidences) if confidences else 0.0
        risk = 1.0 - statistics.mean(correct[index] for index in accepted) if accepted else None
        out[str(threshold)] = {
            "coverage": round(coverage, 4),
            "risk": round(float(risk), 4) if risk is not None else None,
            "accepted": len(accepted),
        }
    return out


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
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--registry", type=Path, default=None)
    args = parser.parse_args()

    rubric = load_rubric(args.rubric)
    tasks = _load_jsonl(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("no tasks found")

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{args.judge}"
    is_mock = args.judge == "mock"
    out_dir = args.out or (ROOT / "results" / "E1_judge" / ("mock" if is_mock else run_id))
    out_dir.mkdir(parents=True, exist_ok=True)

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

    dataset_hash = _sha256(args.tasks)
    prompt_hash = hashlib.sha256(args.rubric.read_bytes() + judge.name.encode("utf-8")).hexdigest()
    git_commit = _git_commit()

    registry_path = args.registry or (out_dir / "registry.sqlite")
    connection = connect(registry_path)
    init_db(connection)
    create_run(
        connection,
        run_id=run_id,
        dataset_hash=dataset_hash,
        model_id=judge.name,
        prompt_hash=prompt_hash,
        rubric_version=rubric.version,
        provider=args.provider,
        model_digest=args.model if args.judge != "mock" else "mock",
        temperature=args.temperature,
        seed=args.seed,
        git_commit=git_commit or "",
        config={
            "judge": args.judge,
            "limit": args.limit,
            "is_mock": is_mock,
            "tasks": str(args.tasks),
        },
    )

    rows: list[dict] = []
    errors: list[dict] = []
    scores_path = out_dir / "judge_scores.jsonl"
    errors_path = out_dir / "errors.jsonl"
    with (
        scores_path.open("w", encoding="utf-8") as scores_handle,
        errors_path.open("w", encoding="utf-8") as errors_handle,
    ):
        for task in tasks:
            try:
                result = judge.score(task, rubric)
            except Exception as exc:  # noqa: BLE001 - quarantine a failed task
                error = {
                    "task_id": task.get("task_id"),
                    "error": type(exc).__name__,
                    "message": str(exc),
                }
                errors.append(error)
                errors_handle.write(json.dumps(error, ensure_ascii=False) + "\n")
                continue

            row = {
                "task_id": result.task_id,
                "judge": result.judge,
                "overall": result.overall,
                "confidence": round(result.mean_confidence(), 4),
                "scores": {
                    name: {
                        "score": score.score,
                        "confidence": score.confidence,
                        "probabilities": score.probabilities,
                        "evidence": score.evidence,
                    }
                    for name, score in result.scores.items()
                },
            }
            rows.append(row)
            scores_handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            add_sample(
                connection,
                sample_id=result.task_id,
                run_id=run_id,
                task_id=result.task_id,
                call_id=str(task.get("call_id", "")),
                condition_name=args.judge,
                output={"overall": result.overall},
            )
            for name, score in result.scores.items():
                log_judge_score(
                    connection,
                    run_id=run_id,
                    sample_id=result.task_id,
                    dimension=name,
                    score=score.score,
                    judge_model=result.judge,
                    confidence=score.confidence,
                    evidence=score.evidence,
                    probabilities=score.probabilities,
                )

    metrics: dict = {
        "run_id": run_id,
        "status": "plumbing" if is_mock else "experimental",
        "valid_for_inference": False,
        "judge": rows[0]["judge"] if rows else args.judge,
        "n_tasks": len(tasks),
        "n_judged": len(rows),
        "n_errors": len(errors),
        "mean_overall": _mean([row["overall"] for row in rows if row["overall"] is not None]),
        "dataset_hash": dataset_hash,
        "prompt_hash": prompt_hash,
        "git_commit": git_commit,
        "rubric_version": rubric.version,
    }

    if args.human:
        human_rows = read_annotations_jsonl(args.human)
        human = _human_by_rater(human_rows, rubric)
        human_icc, min_raters = _human_reliability(human)
        n_raters = len({rater for task in human.values() for rater in task})
        human_reliability_ok = human_icc is not None and min_raters >= 2
        if not human_reliability_ok:
            metrics["valid_for_inference"] = False

        by_task = {row["task_id"]: row for row in rows}
        paired = [
            (by_task[task_id], statistics.mean(raters.values()))
            for task_id, raters in human.items()
            if task_id in by_task and by_task[task_id]["overall"] is not None
        ]
        metrics["valid_for_inference"] = bool(
            not is_mock and human_reliability_ok and len(paired) >= 10
        )
        judge_scores = [float(row["overall"]) for row, _ in paired]
        human_scores = [float(value) for _, value in paired]
        confidences = [float(row["confidence"]) for row, _ in paired]
        correct = [
            1 if abs(judge_value - human_value) <= 0.5 else 0
            for judge_value, human_value in zip(judge_scores, human_scores, strict=True)
        ]
        qwk_pairs, qwk_mean = _qwk_over_raters(rows, human)
        calibration = calibration_slope_intercept(human_scores, judge_scores)

        metrics.update(
            {
                "n_paired": len(paired),
                "n_raters": n_raters,
                "min_raters_per_task": min_raters,
                "human_reliability_ok": human_reliability_ok,
                "human_human_icc_2_k": human_icc,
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
                "pearson": _pearson(judge_scores, human_scores),
                "ccc_judge_vs_human_mean": concordance_correlation_coefficient(
                    judge_scores, human_scores
                ),
                "qwk_pairs": qwk_pairs,
                "qwk_mean_over_raters": qwk_mean,
                "calibration_slope_intercept": calibration,
                "binary_ece_within_0_5": expected_calibration_error(correct, confidences),
                "binary_brier_within_0_5": brier_score(correct, confidences),
                "coverage_at_confidence": _coverage(confidences, correct),
            }
        )
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                log_metric(connection, run_id=run_id, metric=name, value=float(value))

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "tasks": str(args.tasks),
                "human": str(args.human) if args.human else None,
                "judge": args.judge,
                "provider": args.provider,
                "model": args.model,
                "temperature": args.temperature,
                "seed": args.seed,
                "dataset_hash": dataset_hash,
                "prompt_hash": prompt_hash,
                "git_commit": git_commit,
                "is_mock": is_mock,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    connection.close()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
