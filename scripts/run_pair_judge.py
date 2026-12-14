"""Score generated clean/defect pairs with a local or OpenCode decision judge."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.rubric import load_rubric  # noqa: E402
from tr_callqa.eval.pair_tasks import build_tasks_from_pairs  # noqa: E402
from tr_callqa.eval.synthetic import summarize_synthetic  # noqa: E402
from tr_callqa.judge.local_llm import LocalLLMJudge  # noqa: E402
from tr_callqa.judge.opencode_decisions import OpenCodeDecisionsJudge  # noqa: E402


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "data" / "processed" / "synthetic_pairs_v1" / "pairs.jsonl",
    )
    parser.add_argument("--judge", choices=["local", "opencode"], default="local")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="qwen3.5-4b-tr")
    parser.add_argument("--provider", default="opencode-go")
    parser.add_argument(
        "--command",
        default=r"C:\Users\berivan\AppData\Local\Programs\ai.opencode.desktop\resources\opencode-cli.exe",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--prompt-variant",
        choices=["default", "paraphrase", "reverse_order", "neutral_prefix"],
        default="default",
    )
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    tasks = build_tasks_from_pairs(args.pairs)
    tasks = tasks[args.offset :]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("no tasks found")

    if args.judge == "local":
        judge = LocalLLMJudge(
            endpoint=args.endpoint,
            model=args.model,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            prompt_variant=args.prompt_variant,
        )
    else:
        judge = OpenCodeDecisionsJudge(
            provider_id=args.provider,
            model_id=args.model,
            command=args.command,
            timeout=args.timeout,
            prompt_variant=args.prompt_variant,
        )

    rubric = load_rubric(ROOT / "rubrics" / "empathy_v1.json")
    rows_path = args.out.with_suffix(".rows.jsonl")
    errors_path = args.out.with_suffix(".errors.jsonl")
    rows = _load_rows(rows_path) if args.resume else []
    done = {row["task_id"] for row in rows}
    pending = [task for task in tasks if task["task_id"] not in done]

    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        rows_path.open("a" if args.resume else "w", encoding="utf-8") as rows_handle,
        errors_path.open("w", encoding="utf-8") as errors_handle,
    ):

        def record(task: dict, result) -> None:
            row = {
                "task_id": task["task_id"],
                "pair_id": task["pair_id"],
                "condition": task["condition"],
                "scenario": task["scenario"],
                "domain": task["domain"],
                "defect": task["defect"],
                "model": result.judge,
                "repeat": args.repeat,
                "prompt_variant": args.prompt_variant,
                "temperature": args.temperature,
                "overall": result.overall,
                "scores": result.score_dict(),
            }
            rows.append(row)
            rows_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows_handle.flush()

        def record_error(task: dict, exc: Exception) -> None:
            errors_handle.write(
                json.dumps(
                    {
                        "task_id": task["task_id"],
                        "error": type(exc).__name__,
                        "message": str(exc),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            errors_handle.flush()

        if args.concurrency <= 1:
            for index, task in enumerate(pending, start=1):
                try:
                    result = judge.score(task, rubric)
                except Exception as exc:  # noqa: BLE001 - quarantine one bad call
                    record_error(task, exc)
                    print(f"[{index}/{len(pending)}] {task['task_id']} ERROR {type(exc).__name__}")
                    continue
                record(task, result)
                print(f"[{index}/{len(pending)}] {task['task_id']} overall={result.overall}")
        else:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {pool.submit(judge.score, task, rubric): task for task in pending}
                for index, future in enumerate(as_completed(futures), start=1):
                    task = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:  # noqa: BLE001 - quarantine one bad call
                        record_error(task, exc)
                        print(
                            f"[{index}/{len(pending)}] {task['task_id']} ERROR {type(exc).__name__}"
                        )
                        continue
                    record(task, result)
                    print(f"[{index}/{len(pending)}] {task['task_id']} overall={result.overall}")

    summary = summarize_synthetic(rows)
    payload = {
        "judge": args.judge,
        "provider": args.provider,
        "model": args.model,
        "pairs": str(args.pairs),
        "n_tasks_requested": len(tasks),
        "n_rows_total": len(rows),
        "valid_for_inference": False,
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
