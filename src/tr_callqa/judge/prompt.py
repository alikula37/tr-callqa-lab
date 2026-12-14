"""Prompt and typed-decision payload builders for empathy judging."""

from __future__ import annotations

import json

from tr_callqa.empathy.rubric import EmpathyRubric

SYSTEM_PROMPT = """Sen Türkçe bir çağrı merkezi kalite değerlendiricisisin.
Görevin, verilen müşteri turuna ajanın yanıtını empati rubriğine göre puanlamak.
Yalnızca transkriptteki kanıta dayan. Kanıt yoksa düşük güven ver.
Empatiyi maksimize etme; sahte empati, boş vaat ve aşırı özür puanı düşürür.
Müşterinin korunan özelliklerini tahmin etme.
Yanıtı yalnızca JSON olarak ver."""


def _format_dimensions(rubric: EmpathyRubric) -> str:
    blocks = []
    for dimension in rubric.dimensions:
        anchors = "\n".join(
            f"  {score}: {text}" for score, text in sorted(dimension.anchors.items())
        )
        blocks.append(
            f"- {dimension.id} ({dimension.name_tr}, ağırlık {dimension.weight}): "
            f"{dimension.description}\n{anchors}"
        )
    return "\n".join(blocks)


def build_judge_prompt(task: dict, rubric: EmpathyRubric) -> str:
    dimensions = _format_dimensions(rubric)
    instructions = "\n".join(f"- {item}" for item in rubric.instructions)
    schema = {
        "scores": {
            dimension.id: {
                "score": "0-4 arası sayı",
                "confidence": "0-1 arası sayı",
                "evidence": "transkriptten kısa alıntı",
            }
            for dimension in rubric.dimensions
        }
    }
    return f"""{SYSTEM_PROMPT}

RUBRİK: {rubric.version}
{instructions}

BOYUTLAR:
{dimensions}

BAĞLAM:
{task.get("context", "")}

MÜŞTERİ:
{task.get("customer_text", "")}

AJAN YANITI:
{task.get("agent_text", "")}

Şu JSON şemasında yanıt ver:
{json.dumps(schema, ensure_ascii=False, indent=2)}
"""


def build_decision_questions(rubric: EmpathyRubric) -> list[dict]:
    questions = []
    for dimension in rubric.dimensions:
        questions.append(
            {
                "type": "score",
                "name": dimension.id,
                "instructions": (
                    f"{dimension.description} "
                    "Yalnızca transkriptteki kanıta dayan; kanıt yoksa düşük güven ver."
                ),
                "levels": [
                    {"label": str(score), "description": text}
                    for score, text in sorted(dimension.anchors.items())
                ],
            }
        )
    return questions


def build_decision_payload(
    task: dict,
    rubric: EmpathyRubric,
    provider_id: str,
    model_id: str,
) -> dict:
    evidence = (
        f"BAĞLAM:\n{task.get('context', '')}\n\n"
        f"MÜŞTERİ:\n{task.get('customer_text', '')}\n\n"
        f"AJAN YANITI:\n{task.get('agent_text', '')}"
    )
    return {
        "model": {"providerID": provider_id, "id": model_id},
        "input": [{"type": "text", "text": evidence}],
        "questions": build_decision_questions(rubric),
    }
