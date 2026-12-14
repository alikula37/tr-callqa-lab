from fastapi.testclient import TestClient

from tr_callqa.api.app import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_empathy_rubric() -> None:
    response = client.get("/rubrics/empathy")
    assert response.status_code == 200
    payload = response.json()
    assert payload["version"] == "empathy_v1"
    assert len(payload["dimensions"]) == 8


def test_qa_rubric() -> None:
    response = client.get("/rubrics/qa")
    assert response.status_code == 200
    assert len(response.json()["criteria"]) == 8


def test_empathy_score() -> None:
    response = client.post(
        "/empathy/score",
        json={
            "task": {
                "task_id": "t1",
                "customer_text": "Faturam yüksek.",
                "agent_text": "Sizi anlıyorum, hemen bakıyorum.",
            }
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["task_id"] == "t1"
    assert len(payload["scores"]) == 8


def test_empathy_aggregate() -> None:
    scores = {
        "emotion_recognition": 3,
        "validation": 3,
        "compassionate_tone": 3,
        "actionable_care": 3,
        "personalization": 3,
        "honesty_boundaries": 3,
        "repair": 3,
        "cultural_appropriateness": 3,
    }
    response = client.post("/empathy/aggregate", json={"scores": scores})
    assert response.status_code == 200
    assert response.json()["overall"] == 3.0


def test_qa_evaluate_gate() -> None:
    scores = {
        "opening_identification": 4,
        "identity_verification": 2,
        "needs_discovery": 4,
        "accuracy_resolution": 4,
        "compliance_disclosures": 4,
        "empathy_professionalism": 4,
        "conversation_control": 4,
        "closing_next_steps": 4,
    }
    response = client.post("/qa/evaluate", json={"scores": scores})
    assert response.status_code == 200
    payload = response.json()
    assert payload["gate_passed"] is False
    assert "identity_verification" in payload["critical_failures"]


def test_compliance_check() -> None:
    response = client.post(
        "/compliance/check",
        json={"text": "Faturanızda 250 TL fark var."},
    )
    assert response.status_code == 200
    payload = response.json()
    assert "identity_verification_missing" in {flag["code"] for flag in payload["flags"]}
