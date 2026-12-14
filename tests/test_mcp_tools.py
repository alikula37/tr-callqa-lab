from tr_callqa.mcp_server import (
    aggregate_empathy,
    check_compliance,
    evaluate_qa,
    get_rubric,
    score_empathy,
)


def test_get_rubric() -> None:
    assert get_rubric("empathy")["version"] == "empathy_v1"
    assert get_rubric("qa")["version"] == "qa_v1"


def test_score_empathy_is_deterministic() -> None:
    task = {"task_id": "t1", "customer_text": "x", "agent_text": "y"}
    first = score_empathy(task)
    second = score_empathy(task)
    assert first["overall"] == second["overall"]
    assert len(first["scores"]) == 8


def test_aggregate_empathy() -> None:
    result = aggregate_empathy(
        {
            "emotion_recognition": 3,
            "validation": 3,
            "compassionate_tone": 3,
            "actionable_care": 3,
            "personalization": 3,
            "honesty_boundaries": 3,
            "repair": 3,
            "cultural_appropriateness": 3,
        }
    )
    assert result["overall"] == 3.0


def test_evaluate_qa_gate() -> None:
    scores = {
        "opening_identification": 4,
        "identity_verification": 1,
        "needs_discovery": 4,
        "accuracy_resolution": 4,
        "compliance_disclosures": 4,
        "empathy_professionalism": 4,
        "conversation_control": 4,
        "closing_next_steps": 4,
    }
    result = evaluate_qa(scores)
    assert result["gate_passed"] is False


def test_check_compliance_tool() -> None:
    result = check_compliance("Faturanızda 250 TL fark var.")
    assert result["review_required"] is True
