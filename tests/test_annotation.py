import json
from pathlib import Path

import pytest

from tr_callqa.empathy.annotation import (
    Annotation,
    annotation_overall,
    build_call_task,
    build_response_tasks,
    read_annotations_jsonl,
    validate_annotation,
    write_annotations_jsonl,
    write_tasks_jsonl,
)
from tr_callqa.empathy.rubric import load_rubric

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "empathy_v1.json"

CALL = {
    "call_id": "c1",
    "scenario": "billing_dispute",
    "domain": "billing",
    "defects": ["missing_empathy"],
    "turns": [
        {"role": "customer", "text": "Faturam yüksek.", "start_s": 0.0, "end_s": 1.0},
        {"role": "agent", "text": "Hemen bakıyorum.", "start_s": 1.0, "end_s": 2.0},
        {"role": "customer", "text": "Ama bu çok fazla.", "start_s": 2.0, "end_s": 3.0},
        {"role": "agent", "text": "Anlıyorum, kontrol ediyorum.", "start_s": 3.0, "end_s": 4.0},
    ],
}


def test_build_response_tasks() -> None:
    tasks = build_response_tasks(CALL)
    assert len(tasks) == 2
    assert tasks[0].task_id == "c1:t1"
    assert tasks[0].customer_text == "Faturam yüksek."
    assert tasks[0].agent_text == "Hemen bakıyorum."
    assert tasks[1].context


def test_build_call_task() -> None:
    task = build_call_task(CALL)
    assert task.task_id == "c1:call"
    assert "Faturam yüksek." in task.customer_text
    assert "Hemen bakıyorum." in task.agent_text


def test_task_roundtrip(tmp_path) -> None:
    tasks = build_response_tasks(CALL)
    path = write_tasks_jsonl(tasks, tmp_path / "tasks.jsonl")
    assert path.exists()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_annotation_validation_and_overall() -> None:
    rubric = load_rubric(RUBRIC)
    scores = {dimension: 3.0 for dimension in rubric.dimension_ids}
    annotation = Annotation(task_id="c1:t1", rater_id="r1", scores=scores)
    validate_annotation(annotation, rubric)
    assert annotation_overall(annotation, rubric) == 3.0


def test_annotation_missing_dimension_is_rejected() -> None:
    rubric = load_rubric(RUBRIC)
    annotation = Annotation(task_id="c1:t1", rater_id="r1", scores={"repair": 3.0})
    with pytest.raises(ValueError, match="missing dimensions"):
        validate_annotation(annotation, rubric)


def test_annotation_roundtrip(tmp_path) -> None:
    rubric = load_rubric(RUBRIC)
    scores = {dimension: 2.0 for dimension in rubric.dimension_ids}
    annotations = [
        Annotation(task_id="c1:t1", rater_id="r1", scores=scores, overall=2.0),
        Annotation(task_id="c1:t1", rater_id="r2", scores=scores, overall=1.5),
    ]
    path = write_annotations_jsonl(annotations, tmp_path / "annotations.jsonl")
    rows = read_annotations_jsonl(path)
    assert len(rows) == 2
    assert rows[0]["rater_id"] == "r1"
    assert rubric.weighted_score(rows[0]["scores"]) == 2.0


def test_missing_dimension_is_allowed_with_reason() -> None:
    rubric = load_rubric(RUBRIC)
    scores = {dimension: 3.0 for dimension in rubric.dimension_ids}
    scores.pop("repair")
    annotation = Annotation(
        task_id="c1:t1",
        rater_id="r1",
        scores=scores,
        missing={"repair": "no error occurred in this turn"},
    )
    validate_annotation(annotation, rubric)
    assert annotation_overall(annotation, rubric) == 3.0


def test_rater_export_hides_defects(tmp_path) -> None:
    tasks = build_response_tasks(CALL)
    path = write_tasks_jsonl(tasks, tmp_path / "tasks.jsonl")
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert "defects" not in row
    assert "transcript" in row


def test_build_tasks_accepts_call_dataclass() -> None:
    from tr_callqa.data.schema import Call, Turn

    call = Call(
        call_id="c2",
        scenario="billing_dispute",
        domain="billing",
        language="tr",
        turns=[
            Turn(role="customer", text="Faturam yüksek."),
            Turn(role="agent", text="Hemen bakıyorum."),
        ],
    )
    tasks = build_response_tasks(call)
    assert len(tasks) == 1
    assert tasks[0].call_id == "c2"
