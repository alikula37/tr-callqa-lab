"""Run rule-based compliance checks over annotation tasks or calls."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.data.synthetic import load_calls_jsonl  # noqa: E402
from tr_callqa.rag.compliance import check_compliance, default_retriever  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--kind", choices=["tasks", "calls"], default="tasks")
    parser.add_argument("--policies", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "compliance" / "reports.jsonl",
    )
    parser.add_argument("--fail-on-review", action="store_true")
    args = parser.parse_args()

    retriever = default_retriever(args.policies) if args.policies else default_retriever()
    if args.kind == "tasks":
        rows = _load_jsonl(args.input)
        units = [
            {
                "id": row["task_id"],
                "text": row.get("agent_text", ""),
                "context": row.get("context", ""),
            }
            for row in rows
        ]
    else:
        calls = load_calls_jsonl(args.input)
        units = [
            {
                "id": call["call_id"],
                "text": " ".join(
                    turn["text"] for turn in call.get("turns", []) if turn.get("role") == "agent"
                ),
                "context": " ".join(
                    turn["text"] for turn in call.get("turns", []) if turn.get("role") == "customer"
                ),
            }
            for call in calls
        ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    flag_counts: Counter[str] = Counter()
    review_required = 0
    with args.out.open("w", encoding="utf-8") as handle:
        for unit in units:
            report = check_compliance(unit["text"], retriever, context=unit["context"])
            payload = {"id": unit["id"], **report.to_dict()}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            review_required += int(report.review_required)
            for flag in report.flags:
                flag_counts[flag.code] += 1

    summary = {
        "out": str(args.out),
        "n_units": len(units),
        "review_required": review_required,
        "review_rate": round(review_required / len(units), 4) if units else 0.0,
        "flags": dict(flag_counts.most_common()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.fail_on_review and review_required:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
