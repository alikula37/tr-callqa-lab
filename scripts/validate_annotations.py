"""Validate rater annotations before computing agreement."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.annotation import (  # noqa: E402
    Annotation,
    read_annotations_jsonl,
    validate_annotation,
)
from tr_callqa.empathy.rubric import load_rubric  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, default=ROOT / "rubrics" / "empathy_v1.json")
    parser.add_argument("--require-evidence", action="store_true")
    args = parser.parse_args()

    rubric = load_rubric(args.rubric)
    rows = read_annotations_jsonl(args.annotations)
    errors = []
    seen = set()
    missing_counts: Counter[str] = Counter()
    dimension_counts: Counter[str] = Counter()

    for index, row in enumerate(rows, start=1):
        key = (row.get("task_id"), row.get("rater_id"))
        if key in seen:
            errors.append({"row": index, "error": "duplicate task_id/rater_id"})
        seen.add(key)
        try:
            annotation = Annotation(
                task_id=str(row.get("task_id", "")),
                rater_id=str(row.get("rater_id", "")),
                scores=row.get("scores", {}),
                confidence=float(row.get("confidence", 1.0)),
                notes=str(row.get("notes", "")),
                evidence=str(row.get("evidence", "")),
                overall=row.get("overall"),
                missing=row.get("missing", {}),
                evidence_by_dimension=row.get("evidence_by_dimension", {}),
                adjudicated_by=str(row.get("adjudicated_by", "")),
                adjudicated_scores=row.get("adjudicated_scores", {}),
                metadata=row.get("metadata", {}),
            )
            validate_annotation(
                annotation,
                rubric,
                require_evidence=args.require_evidence,
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            errors.append({"row": index, "error": str(exc)})
            continue
        missing_counts.update(row.get("missing", {}).keys())
        dimension_counts.update(row.get("scores", {}).keys())

    summary = {
        "annotations": len(rows),
        "errors": len(errors),
        "unique_task_rater_pairs": len(seen),
        "missing_counts": dict(missing_counts),
        "dimension_counts": dict(dimension_counts),
        "error_details": errors[:20],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
