"""Build DPO/ORPO preference pairs from paired steering runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreferencePair:
    task_id: str
    prompt: str
    chosen: str
    rejected: str
    margin: float
    baseline_condition: str
    treatment_condition: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_pairs(
    rows: list[dict],
    baseline: str = "baseline",
    treatment: str = "empathy",
    min_margin: float = 0.5,
) -> list[PreferencePair]:
    by_task: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], {})[row["condition"]] = row

    pairs = []
    for task_id, conditions in by_task.items():
        left = conditions.get(baseline)
        right = conditions.get(treatment)
        if not left or not right:
            continue
        if left.get("overall") is None or right.get("overall") is None:
            continue
        margin = float(right["overall"]) - float(left["overall"])
        if margin < min_margin:
            continue
        pairs.append(
            PreferencePair(
                task_id=task_id,
                prompt=str(right.get("prompt", left.get("prompt", ""))),
                chosen=str(right.get("text", "")),
                rejected=str(left.get("text", "")),
                margin=round(margin, 4),
                baseline_condition=baseline,
                treatment_condition=treatment,
            )
        )
    return pairs


def write_pairs_jsonl(pairs: list[PreferencePair], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")
    return out


def load_pairs_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
