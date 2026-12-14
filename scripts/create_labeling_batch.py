"""Create a rater-facing labeling batch with a shared calibration set."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.data.synthetic import GenerateConfig, generate_calls  # noqa: E402
from tr_callqa.empathy.annotation import (  # noqa: E402
    build_response_tasks,
    write_tasks_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-calls", type=int, default=40)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--shared", type=int, default=10)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "processed" / "labeling_batch_v1",
    )
    args = parser.parse_args()

    if args.n_calls < 1:
        raise SystemExit("--n-calls must be >= 1")
    if args.shared < 0:
        raise SystemExit("--shared must be >= 0")

    calls = generate_calls(
        GenerateConfig(n_calls=args.n_calls, seed=args.seed, audio_mode="none"),
        args.out / "calls",
    )
    tasks = [task for call in calls for task in build_response_tasks(call)]
    random.Random(args.seed).shuffle(tasks)

    shared = tasks[: args.shared]
    remaining = tasks[args.shared :]
    split = len(remaining) // 2
    rater_a = remaining[:split]
    rater_b = remaining[split:]

    args.out.mkdir(parents=True, exist_ok=True)
    write_tasks_jsonl(shared, args.out / "tasks_shared.jsonl")
    write_tasks_jsonl(rater_a, args.out / "tasks_rater_a.jsonl")
    write_tasks_jsonl(rater_b, args.out / "tasks_rater_b.jsonl")

    truth = [
        {"call_id": call.call_id, "defects": call.defects, "scenario": call.scenario}
        for call in calls
    ]
    (args.out / "analysis_truth.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in truth) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "n_calls": len(calls),
        "n_tasks": len(tasks),
        "n_shared": len(shared),
        "n_rater_a": len(rater_a),
        "n_rater_b": len(rater_b),
        "rubric_version": "empathy_v1",
        "warning": "Do not give analysis_truth.jsonl to raters.",
    }
    (args.out / "batch_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "README.md").write_text(
        "# Labeling batch v1\n\n"
        "Rater A: `tasks_rater_a.jsonl` + `tasks_shared.jsonl`\n\n"
        "Rater B: `tasks_rater_b.jsonl` + `tasks_shared.jsonl`\n\n"
        "Do not open `analysis_truth.jsonl`; it contains hidden defect labels.\n\n"
        "Follow `docs/annotation-guide.md` and `docs/labeling-runbook.md`.\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
