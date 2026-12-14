"""Compute QWK and ICC from empathy annotation JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.annotation import read_annotations_jsonl  # noqa: E402
from tr_callqa.empathy.metrics import (  # noqa: E402
    group_by_task,
    icc_2_1,
    pairwise_qwk,
)
from tr_callqa.empathy.rubric import load_rubric  # noqa: E402


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument(
        "--rubric",
        type=Path,
        default=ROOT / "rubrics" / "empathy_v1.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "E1_empathy" / "agreement.json",
    )
    args = parser.parse_args()

    rubric = load_rubric(args.rubric)
    annotations = read_annotations_jsonl(args.annotations)
    if not annotations:
        raise SystemExit("no annotations found")

    rows = []
    for annotation in annotations:
        scores = annotation.get("scores", {})
        rubric.validate_scores(scores)
        overall = annotation.get("overall")
        if overall is None:
            overall = rubric.weighted_score(scores)
        rows.append(
            {
                "task_id": annotation["task_id"],
                "rater_id": annotation["rater_id"],
                "overall": float(overall),
                "scores": scores,
            }
        )

    ratings = group_by_task(rows, score_key="overall")
    rater_ids = sorted({row["rater_id"] for row in rows})
    task_ids = sorted(ratings)
    matrix = [
        [ratings[task_id].get(rater, float("nan")) for rater in rater_ids] for task_id in task_ids
    ]

    try:
        icc = round(icc_2_1(matrix), 4)
    except ValueError:
        icc = None

    per_dimension = {}
    for dimension in rubric.dimension_ids:
        dimension_rows = [
            {
                "task_id": row["task_id"],
                "rater_id": row["rater_id"],
                "score": row["scores"][dimension],
            }
            for row in rows
        ]
        grouped = group_by_task(dimension_rows, score_key="score")
        pairs = pairwise_qwk(grouped)
        per_dimension[dimension] = {
            "pairs": pairs,
            "mean_qwk": _mean([pair["qwk"] for pair in pairs]),
        }

    payload = {
        "rubric_version": rubric.version,
        "n_annotations": len(rows),
        "n_tasks": len(task_ids),
        "n_raters": len(rater_ids),
        "overall_qwk_pairs": pairwise_qwk(ratings),
        "overall_icc_2_1": icc,
        "per_dimension": per_dimension,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "n_tasks": payload["n_tasks"],
                "n_raters": payload["n_raters"],
                "overall_icc_2_1": payload["overall_icc_2_1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
