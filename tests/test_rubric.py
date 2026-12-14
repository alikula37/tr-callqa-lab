from pathlib import Path

import pytest

from tr_callqa.empathy.rubric import load_rubric

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "empathy_v1.json"


def test_load_rubric() -> None:
    rubric = load_rubric(RUBRIC)
    assert rubric.version == "empathy_v1"
    assert rubric.language == "tr"
    assert len(rubric.dimensions) == 8
    assert abs(sum(d.weight for d in rubric.dimensions) - 1.0) < 1e-9
    assert "emotion_recognition" in rubric.dimension_ids


def test_weighted_score_bounds() -> None:
    rubric = load_rubric(RUBRIC)
    perfect = {dimension: 4.0 for dimension in rubric.dimension_ids}
    zero = {dimension: 0.0 for dimension in rubric.dimension_ids}
    assert rubric.weighted_score(perfect) == 4.0
    assert rubric.weighted_score(zero) == 0.0


def test_weighted_score_uses_weights() -> None:
    rubric = load_rubric(RUBRIC)
    scores = {dimension: 0.0 for dimension in rubric.dimension_ids}
    scores["actionable_care"] = 4.0
    assert rubric.weighted_score(scores) == pytest.approx(0.8)


def test_missing_dimension_is_rejected() -> None:
    rubric = load_rubric(RUBRIC)
    with pytest.raises(ValueError, match="missing dimensions"):
        rubric.weighted_score({"emotion_recognition": 1.0})


def test_out_of_range_is_rejected() -> None:
    rubric = load_rubric(RUBRIC)
    scores = {dimension: 1.0 for dimension in rubric.dimension_ids}
    scores["repair"] = 5.0
    with pytest.raises(ValueError, match="must be in"):
        rubric.validate_scores(scores)


def test_score_label() -> None:
    rubric = load_rubric(RUBRIC)
    assert rubric.score_label(0) == "yok"
    assert rubric.score_label(2) == "kısmi"
    assert rubric.score_label(4) == "güçlü"
