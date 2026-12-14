"""Export empathy annotation tasks as JSONL for Label Studio/Argilla."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.data.synthetic import load_calls_jsonl  # noqa: E402
from tr_callqa.empathy.annotation import (  # noqa: E402
    build_call_task,
    build_response_tasks,
    write_tasks_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calls",
        type=Path,
        default=ROOT / "data" / "processed" / "synthetic_calls" / "calls.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "processed" / "annotation_tasks.jsonl",
    )
    parser.add_argument("--mode", choices=["response", "call"], default="response")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rubric-version", default="empathy_v1")
    args = parser.parse_args()

    calls = load_calls_jsonl(args.calls)
    if args.limit is not None:
        calls = calls[: args.limit]

    tasks = []
    for call in calls:
        if args.mode == "call":
            tasks.append(build_call_task(call, args.rubric_version))
        else:
            tasks.extend(build_response_tasks(call, args.rubric_version))

    write_tasks_jsonl(tasks, args.out)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "mode": args.mode,
                "n_calls": len(calls),
                "n_tasks": len(tasks),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
