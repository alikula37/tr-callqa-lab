from pathlib import Path

import pytest

from tr_callqa.qa.scorecard import load_qa_rubric

ROOT = Path(__file__).resolve().parents[1]
RUBRIC = ROOT / "rubrics" / "qa_v1.json"


def test_load_qa_rubric() -> None:
    rubric = load_qa_rubric(RUBRIC)
    assert rubric.version == "qa_v1"
    assert len(rubric.criteria) == 8
    assert abs(sum(criterion.weight for criterion in rubric.criteria) - 1.0) < 1e-9
    assert any(criterion.critical for criterion in rubric.criteria)


def test_weighted_score_and_critical_gate() -> None:
    rubric = load_qa_rubric(RUBRIC)
    scores = {criterion: 4.0 for criterion in rubric.criterion_ids}
    evaluation = rubric.evaluate(scores)
    assert evaluation["overall"] == 4.0
    assert evaluation["gate_passed"] is True
    assert evaluation["critical_failures"] == []

    scores["identity_verification"] = 1.0
    evaluation = rubric.evaluate(scores)
    assert "identity_verification" in evaluation["critical_failures"]
    assert evaluation["review_required"] is True
    assert evaluation["gate_passed"] is False
    assert evaluation["display_label"] == "inceleme gerekli"


def test_partial_verification_is_below_gate() -> None:
    rubric = load_qa_rubric(RUBRIC)
    scores = {criterion: 4.0 for criterion in rubric.criterion_ids}
    scores["identity_verification"] = 2.0
    evaluation = rubric.evaluate(scores)
    assert "identity_verification" in evaluation["critical_failures"]
    assert evaluation["gate_passed"] is False


def test_missing_critical_is_review_required() -> None:
    rubric = load_qa_rubric(RUBRIC)
    scores = {criterion: 3.0 for criterion in rubric.criterion_ids}
    scores.pop("compliance_disclosures")
    evaluation = rubric.evaluate(
        scores,
        missing={"compliance_disclosures": "evidence missing"},
    )
    assert "compliance_disclosures" in evaluation["critical_failures"]
    assert evaluation["review_required"] is True


def test_not_applicable_critical_does_not_fail_gate() -> None:
    rubric = load_qa_rubric(RUBRIC)
    scores = {criterion: 4.0 for criterion in rubric.criterion_ids}
    scores.pop("identity_verification")
    evaluation = rubric.evaluate(
        scores,
        not_applicable={"identity_verification": "no account access in this call"},
    )
    assert evaluation["critical_failures"] == []
    assert evaluation["gate_passed"] is True
    assert evaluation["coverage"] == pytest.approx(0.85)


def test_invalid_scores_are_rejected() -> None:
    rubric = load_qa_rubric(RUBRIC)
    with pytest.raises(ValueError, match="missing criteria"):
        rubric.weighted_score({"opening_identification": 2.0})
    scores = {criterion: 2.0 for criterion in rubric.criterion_ids}
    scores["accuracy_resolution"] = 5.0
    with pytest.raises(ValueError, match="must be in"):
        rubric.validate_scores(scores)
