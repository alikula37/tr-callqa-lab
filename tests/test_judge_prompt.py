from pathlib import Path

import pytest

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.judge.prompt import (
    build_decision_payload,
    build_decision_questions,
    build_judge_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "empathy_v1.json"

TASK = {
    "task_id": "c1:t1",
    "context": "customer: Faturam yüksek.",
    "customer_text": "Faturam yüksek.",
    "agent_text": "Sizi anlıyorum, hemen kontrol ediyorum.",
}


def test_decision_questions_cover_rubric() -> None:
    rubric = load_rubric(RUBRIC)
    questions = build_decision_questions(rubric)
    assert [question["name"] for question in questions] == list(rubric.dimension_ids)
    assert all(question["type"] == "score" for question in questions)
    assert all(len(question["levels"]) == 5 for question in questions)


def test_decision_payload_is_well_formed() -> None:
    rubric = load_rubric(RUBRIC)
    payload = build_decision_payload(
        TASK,
        rubric,
        provider_id="opencode-go",
        model_id="test-model",
    )
    assert payload["model"] == {"providerID": "opencode-go", "id": "test-model"}
    assert payload["input"][0]["type"] == "text"
    assert "Faturam yüksek" in payload["input"][0]["text"]
    assert "Sizi anlıyorum" in payload["input"][0]["text"]
    assert "sahte empati" in payload["input"][0]["text"].lower()
    assert len(payload["questions"]) == len(rubric.dimensions) + 1
    assert payload["questions"][-1]["name"] == "has_sufficient_evidence"


def test_judge_prompt_contains_evidence_and_schema() -> None:
    rubric = load_rubric(RUBRIC)
    prompt = build_judge_prompt(TASK, rubric)
    assert rubric.version in prompt
    assert "actionable_care" in prompt
    assert "Sizi anlıyorum" in prompt
    assert "scores" in prompt


def test_paraphrase_variant_reverses_dimensions() -> None:
    rubric = load_rubric(RUBRIC)
    default = build_decision_questions(rubric)
    paraphrased = build_decision_questions(rubric, variant="paraphrase")
    assert [question["name"] for question in paraphrased] == list(reversed(rubric.dimension_ids))
    assert [question["name"] for question in default] == list(rubric.dimension_ids)


def test_neutral_prefix_variant_adds_context() -> None:
    rubric = load_rubric(RUBRIC)
    payload = build_decision_payload(
        TASK,
        rubric,
        provider_id="opencode-go",
        model_id="test-model",
        variant="neutral_prefix",
    )
    text = payload["input"][0]["text"]
    assert "GÖRÜŞME:\nBu transkript bir çağrı merkezi görüşmesinden alınmıştır." in text


def test_unknown_prompt_variant_is_rejected() -> None:
    rubric = load_rubric(RUBRIC)
    with pytest.raises(ValueError, match="unknown prompt variant"):
        build_judge_prompt(TASK, rubric, variant="missing")
