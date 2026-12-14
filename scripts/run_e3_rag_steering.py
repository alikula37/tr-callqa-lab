"""E3: baseline prompt vs empathy prompt plus retrieved exemplars."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.rubric import load_rubric  # noqa: E402
from tr_callqa.judge.local_llm import LocalLLMJudge  # noqa: E402
from tr_callqa.judge.mock import MockJudge  # noqa: E402
from tr_callqa.judge.opencode_decisions import OpenCodeDecisionsJudge  # noqa: E402
from tr_callqa.steering.compare import compare_conditions  # noqa: E402
from tr_callqa.steering.exemplars import (  # noqa: E402
    ExemplarRetriever,
    as_prompt_examples,
    load_exemplars,
)
from tr_callqa.steering.generator import (  # noqa: E402
    LocalChatGenerator,
    MockGenerator,
    OpenCodeTextGenerator,
)
from tr_callqa.steering.prompts import (  # noqa: E402
    BASELINE_SYSTEM,
    EMPATHY_SYSTEM,
    build_response_prompt,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _judge(args):
    if args.judge == "mock":
        return MockJudge()
    if args.judge == "opencode":
        return OpenCodeDecisionsJudge(
            provider_id=args.provider,
            model_id=args.model,
            command=args.command,
            api_base=args.api_base,
        )
    return LocalLLMJudge(endpoint=args.endpoint, model=args.model)


def _generator(args):
    if args.generator == "mock":
        return MockGenerator()
    if args.generator == "opencode":
        return OpenCodeTextGenerator(
            provider_id=args.provider,
            model_id=args.model,
            command=args.command,
            api_base=args.api_base,
        )
    return LocalChatGenerator(endpoint=args.endpoint, model=args.model)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "data" / "processed" / "annotation_tasks.jsonl",
    )
    parser.add_argument("--judge", choices=["mock", "opencode", "local"], default="mock")
    parser.add_argument("--generator", choices=["mock", "opencode", "local"], default="mock")
    parser.add_argument("--provider", default="opencode-go")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--command", default="opencode")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/v1/chat/completions")
    parser.add_argument(
        "--exemplars",
        type=Path,
        default=ROOT / "data" / "exemplars" / "empathy_examples.yaml",
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "E3_rag")
    args = parser.parse_args()

    rubric = load_rubric(ROOT / "rubrics" / "empathy_v1.json")
    tasks = _load_jsonl(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    judge = _judge(args)
    generator = _generator(args)
    retriever = ExemplarRetriever(load_exemplars(args.exemplars))

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out / "responses.jsonl").open("w", encoding="utf-8") as handle:
        for task in tasks:
            query = f"{task.get('customer_text', '')} {task.get('context', '')}"
            exemplars = as_prompt_examples(retriever.search(query, top_k=args.top_k))
            for condition, system_prompt, example_items in (
                ("baseline", BASELINE_SYSTEM, None),
                ("rag", EMPATHY_SYSTEM, exemplars),
            ):
                text = generator.generate(task, system_prompt, example_items)
                judged_task = dict(task)
                judged_task["agent_text"] = text
                result = judge.score(judged_task, rubric)
                row = {
                    "task_id": task["task_id"],
                    "condition": condition,
                    "text": text,
                    "prompt": build_response_prompt(task, system_prompt, example_items),
                    "overall": result.overall,
                    "scores": result.score_dict(),
                    "judge": result.judge,
                    "exemplar_ids": [
                        exemplar["customer"][:20] for exemplar in (example_items or [])
                    ],
                }
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = compare_conditions(rows, baseline="baseline", treatment="rag")
    metrics.update(
        {
            "status": "plumbing"
            if generator.name.startswith("mock") or judge.name.startswith("mock")
            else "experimental",
            "generator": generator.name,
            "judge": judge.name,
            "n_tasks": len(tasks),
            "top_k": args.top_k,
        }
    )
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
