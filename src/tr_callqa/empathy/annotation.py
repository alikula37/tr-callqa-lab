"""Annotation tasks and records for the empathy rubric."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tr_callqa.empathy.rubric import EmpathyRubric


@dataclass(frozen=True)
class AnnotationTask:
    task_id: str
    call_id: str
    scenario: str
    domain: str
    turn_index: int
    customer_text: str
    agent_text: str
    context: str
    defects: tuple[str, ...] = ()
    rubric_version: str = "empathy_v1"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Annotation:
    task_id: str
    rater_id: str
    scores: dict[str, float]
    confidence: float = 1.0
    notes: str = ""
    evidence: str = ""
    overall: float | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _context_before(turns: list[dict], index: int, window: int = 2) -> str:
    start = max(0, index - window)
    return " ".join(f"{turn['role']}: {turn['text']}" for turn in turns[start:index])


def build_response_tasks(
    call: dict,
    rubric_version: str = "empathy_v1",
) -> list[AnnotationTask]:
    turns = call.get("turns", [])
    tasks: list[AnnotationTask] = []
    for index, turn in enumerate(turns):
        if turn.get("role") != "agent":
            continue
        previous_customer = next(
            (prior for prior in reversed(turns[:index]) if prior.get("role") == "customer"),
            None,
        )
        if previous_customer is None:
            continue
        tasks.append(
            AnnotationTask(
                task_id=f"{call['call_id']}:t{index}",
                call_id=call["call_id"],
                scenario=call.get("scenario", ""),
                domain=call.get("domain", ""),
                turn_index=index,
                customer_text=previous_customer["text"],
                agent_text=turn["text"],
                context=_context_before(turns, index),
                defects=tuple(call.get("defects", [])),
                rubric_version=rubric_version,
            )
        )
    return tasks


def build_call_task(call: dict, rubric_version: str = "empathy_v1") -> AnnotationTask:
    turns = call.get("turns", [])
    return AnnotationTask(
        task_id=f"{call['call_id']}:call",
        call_id=call["call_id"],
        scenario=call.get("scenario", ""),
        domain=call.get("domain", ""),
        turn_index=-1,
        customer_text=" ".join(turn["text"] for turn in turns if turn.get("role") == "customer"),
        agent_text=" ".join(turn["text"] for turn in turns if turn.get("role") == "agent"),
        context=f"{call.get('scenario', '')} / {call.get('domain', '')}",
        defects=tuple(call.get("defects", [])),
        rubric_version=rubric_version,
    )


def validate_annotation(annotation: Annotation, rubric: EmpathyRubric) -> None:
    rubric.validate_scores(annotation.scores)
    if not 0.0 <= annotation.confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    overall = annotation.overall
    if overall is None:
        overall = rubric.weighted_score(annotation.scores)
    if not 0.0 <= overall <= 4.0:
        raise ValueError("overall must be in [0, 4]")


def annotation_overall(annotation: Annotation, rubric: EmpathyRubric) -> float:
    if annotation.overall is not None:
        return float(annotation.overall)
    return rubric.weighted_score(annotation.scores)


def write_tasks_jsonl(tasks: list[AnnotationTask], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")
    return out


def write_annotations_jsonl(annotations: list[Annotation], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for annotation in annotations:
            handle.write(json.dumps(annotation.to_dict(), ensure_ascii=False) + "\n")
    return out


def read_annotations_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
