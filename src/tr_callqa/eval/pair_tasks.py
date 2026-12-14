"""Turn generated clean/defect pairs into judge tasks."""

from __future__ import annotations

import json
from pathlib import Path

SPEAKERS = {"customer": "MÜŞTERİ", "agent": "AJAN"}


def format_transcript(turns: list[dict]) -> str:
    lines = []
    for turn in turns:
        speaker = SPEAKERS.get(turn.get("role", ""), turn.get("role", "").upper())
        lines.append(f"{speaker}: {turn.get('text', '')}")
    return "\n".join(lines)


def read_pairs_jsonl(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_tasks(rows: list[dict]) -> list[dict]:
    """One task per call; the full dialogue is the judge-visible transcript."""
    tasks = []
    for row in rows:
        tasks.append(
            {
                "task_id": f"{row['pair_id']}_{row['condition']}",
                "pair_id": row["pair_id"],
                "condition": row["condition"],
                "scenario": row.get("scenario", ""),
                "domain": row.get("domain", ""),
                "defect": row.get("defect", ""),
                "transcript": format_transcript(row.get("turns", [])),
            }
        )
    return tasks


def build_tasks_from_pairs(path: str | Path) -> list[dict]:
    return build_tasks(read_pairs_jsonl(path))
