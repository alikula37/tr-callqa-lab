from tr_callqa.steering.generator import MockGenerator
from tr_callqa.steering.prompts import (
    BASELINE_SYSTEM,
    EMPATHY_SYSTEM,
    build_response_prompt,
)

TASK = {
    "customer_text": "Faturam çok yüksek geldi, sinirliyim.",
    "context": "customer: Merhaba.\nagent: Buyurun.",
}


def test_empathy_prompt_contains_guardrails() -> None:
    prompt = build_response_prompt(TASK, EMPATHY_SYSTEM)
    assert "duygusunu tanı" in prompt
    assert "Sahte empati" in prompt
    assert TASK["customer_text"] in prompt


def test_exemplars_are_included() -> None:
    prompt = build_response_prompt(
        TASK,
        EMPATHY_SYSTEM,
        [{"customer": "Müşteri üzgün.", "response": "Sizi anlıyorum."}],
    )
    assert "EMPATİ ÖRNEKLERİ" in prompt
    assert "Sizi anlıyorum." in prompt


def test_mock_generator_is_condition_sensitive() -> None:
    generator = MockGenerator()
    baseline = generator.generate(TASK, BASELINE_SYSTEM)
    empathy = generator.generate(TASK, EMPATHY_SYSTEM)
    assert baseline != empathy
    assert "anlıyorum" in empathy.lower()
