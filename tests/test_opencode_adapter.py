from pathlib import Path

import pytest

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.judge.opencode_decisions import OpenCodeDecisionsJudge

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "empathy_v1.json"
TASK = {"task_id": "c1:t1", "customer_text": "x", "agent_text": "y"}


def _fake_response(rubric, score: float = 3.0) -> dict:
    answers = []
    for dimension in rubric.dimensions:
        answers.append(
            {
                "type": "score",
                "name": dimension.id,
                "score": score,
                "confidence": 0.8,
                "probabilities": [
                    {"value": 3, "label": "3", "probability": 0.7},
                    {"value": 4, "label": "4", "probability": 0.3},
                ],
            }
        )
    return {"data": {"answers": answers}}


def test_opencode_adapter_parses_scores(monkeypatch) -> None:
    rubric = load_rubric(RUBRIC)
    judge = OpenCodeDecisionsJudge(provider_id="opencode-go", model_id="test")
    monkeypatch.setattr(judge, "_call", lambda payload: _fake_response(rubric))
    result = judge.score(TASK, rubric)
    assert result.overall == 3.3
    assert result.scores["repair"].probabilities[3] == 0.7
    assert result.scores["repair"].confidence == 0.8
    assert result.judge == "opencode:opencode-go/test"


def test_opencode_adapter_rejects_missing_dimension(monkeypatch) -> None:
    rubric = load_rubric(RUBRIC)
    judge = OpenCodeDecisionsJudge(provider_id="opencode-go", model_id="test")
    response = _fake_response(rubric)
    response["data"]["answers"] = response["data"]["answers"][:-1]
    monkeypatch.setattr(judge, "_call", lambda payload: response)
    with pytest.raises(ValueError, match="did not return dimensions"):
        judge.score(TASK, rubric)
