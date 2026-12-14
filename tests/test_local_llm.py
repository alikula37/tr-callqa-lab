import json
from pathlib import Path

import pytest

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.judge.local_llm import LocalLLMJudge, parse_json_content

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "empathy_v1.json"
TASK = {"task_id": "c1:t1", "customer_text": "x", "agent_text": "y"}


def test_parse_plain_json() -> None:
    assert parse_json_content('{"a": 1}') == {"a": 1}


def test_parse_fenced_json() -> None:
    text = '```json\n{"a": 1}\n```'
    assert parse_json_content(text) == {"a": 1}


def test_parse_json_with_prose() -> None:
    text = 'Here is the result:\n{"a": 1}\nDone.'
    assert parse_json_content(text) == {"a": 1}


def test_local_judge_parses_model_output(monkeypatch) -> None:
    rubric = load_rubric(RUBRIC)
    payload = {
        "scores": {
            dimension.id: {
                "score": 2.5,
                "confidence": 0.6,
                "evidence": "quote",
            }
            for dimension in rubric.dimensions
        }
    }
    judge = LocalLLMJudge()
    monkeypatch.setattr(judge, "_request", lambda prompt: json.dumps(payload))
    result = judge.score(TASK, rubric)
    assert result.overall == 2.5
    assert result.scores["validation"].evidence == "quote"


def test_local_judge_rejects_missing_dimension(monkeypatch) -> None:
    rubric = load_rubric(RUBRIC)
    judge = LocalLLMJudge()
    monkeypatch.setattr(judge, "_request", lambda prompt: json.dumps({"scores": {}}))
    with pytest.raises(ValueError, match="did not return dimension"):
        judge.score(TASK, rubric)
