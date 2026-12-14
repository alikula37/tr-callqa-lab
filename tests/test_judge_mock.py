from pathlib import Path

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.judge.mock import MockJudge

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "empathy_v1.json"
TASK = {"task_id": "c1:t1", "customer_text": "x", "agent_text": "y"}


def test_mock_judge_covers_all_dimensions() -> None:
    rubric = load_rubric(RUBRIC)
    result = MockJudge().score(TASK, rubric)
    assert set(result.score_dict()) == set(rubric.dimension_ids)
    assert 0.0 <= result.overall <= 4.0
    assert 0.0 <= result.mean_confidence() <= 1.0


def test_mock_judge_is_deterministic() -> None:
    rubric = load_rubric(RUBRIC)
    judge = MockJudge()
    first = judge.score(TASK, rubric)
    second = judge.score(TASK, rubric)
    assert first.score_dict() == second.score_dict()
    assert first.overall == second.overall
