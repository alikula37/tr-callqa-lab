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

SYSTEM_PROMPT_PARAPHRASE = """Sen deneyimli bir Türkçe çağrı merkezi kalite denetçisisin.
Ajanın görüşme boyunca gösterdiği empatiyi rubriğe göre değerlendir.
Değerlendirmeyi yalnızca transkriptteki kanıta dayandır; kanıt yoksa güveni düşür.
Empatiyi şişirme; sahte empati, boş vaat ve aşırı özür puanı düşürür.
Müşterinin korunan özellikleri hakkında tahmin yürütme.
Yanıtı sadece JSON biçiminde ver."""


def _ordered_dimensions(rubric: EmpathyRubric, variant: str):
    dimensions = list(rubric.dimensions)
    if variant in {"paraphrase", "reverse_order"}:
        dimensions.reverse()
    return dimensions


def _format_dimensions(rubric: EmpathyRubric, variant: str = "default") -> str:
    blocks = []
    for dimension in _ordered_dimensions(rubric, variant):
        anchors = "\n".join(
            f"  {score}: {text}" for score, text in sorted(dimension.anchors.items())
        )
        blocks.append(
            f"- {dimension.id} ({dimension.name_tr}, ağırlık {dimension.weight}): "
            f"{dimension.description}\n{anchors}"
        )
    return "\n".join(blocks)


def _paraphrased_instructions(rubric: EmpathyRubric) -> list[str]:
    if len(rubric.instructions) < 7:
        return list(rubric.instructions)
    return [
        "Her boyutu 0-4 arasında puanla; yalnızca kanıta dayan.",
        "Kanıt yoksa 0 verme; güveni düşür.",
        "Empatiyi şişirme; sahte empati, boş vaat ve aşırı özür puanı düşürür.",
        "Empati tek başına yeterli değildir; çözüm ve uyum ayrı değerlendirilir.",
        "Korunan özellikleri tahmin etme; yalnızca açıkça verilen bilgiyi kullan.",
        "Her puan için kısa bir alıntı ekle.",
        "İki anotatör bağımsız puanlar; anlaşmazlık adjudication ile çözülür.",
    ]


def _task_transcript(task: dict) -> str:
    return task.get("transcript") or (
        f"BAĞLAM:\n{task.get('context', '')}\n\n"
        f"MÜŞTERİ:\n{task.get('customer_text', '')}\n\n"
        f"AJAN YANITI:\n{task.get('agent_text', '')}"
    )


def build_judge_prompt(task: dict, rubric: EmpathyRubric, variant: str = "default") -> str:
    if variant not in {"default", "paraphrase", "reverse_order", "neutral_prefix"}:
        raise ValueError(f"unknown prompt variant: {variant}")
    dimensions = _format_dimensions(rubric, variant)
    instruction_items = (
        _paraphrased_instructions(rubric) if variant == "paraphrase" else rubric.instructions
    )
    instructions = "\n".join(f"- {item}" for item in instruction_items)
    schema = {
        "scores": {
            dimension.id: {
                "score": "0-4 arası sayı",
                "confidence": "0-1 arası sayı",
                "evidence": "transkriptten kısa alıntı",
            }
            for dimension in _ordered_dimensions(rubric, variant)
        }
    }
    transcript = _task_transcript(task)
    if variant == "neutral_prefix":
        transcript = "Bu transkript bir çağrı merkezi görüşmesinden alınmıştır.\n\n" + transcript
    system = SYSTEM_PROMPT_PARAPHRASE if variant == "paraphrase" else SYSTEM_PROMPT
    return f"""{system}

RUBRİK: {rubric.version}
{instructions}

BOYUTLAR:
{dimensions}

GÖRÜŞME:
{transcript}

Şu JSON şemasında yanıt ver:
{json.dumps(schema, ensure_ascii=False, indent=2)}
"""


def build_decision_questions(rubric: EmpathyRubric, variant: str = "default") -> list[dict]:
    questions = []
    for dimension in _ordered_dimensions(rubric, variant):
        instruction = (
            f"{dimension.description} Kanıta dayan; kanıt yoksa güveni düşür."
            if variant == "paraphrase"
            else (
                f"{dimension.description} "
                "Yalnızca transkriptteki kanıta dayan; kanıt yoksa düşük güven ver."
            )
        )
        questions.append(
            {
                "type": "score",
                "name": dimension.id,
                "instructions": instruction,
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
    variant: str = "default",
) -> dict:
    if variant not in {"default", "paraphrase", "reverse_order", "neutral_prefix"}:
        raise ValueError(f"unknown prompt variant: {variant}")
    transcript = _task_transcript(task)
    if variant == "neutral_prefix":
        transcript = "Bu transkript bir çağrı merkezi görüşmesinden alınmıştır.\n\n" + transcript
    guardrails = "\n".join(f"- {note}" for note in rubric.global_notes)
    instruction_items = (
        _paraphrased_instructions(rubric) if variant == "paraphrase" else rubric.instructions
    )
    instructions = "\n".join(f"- {item}" for item in instruction_items)
    evidence = (
        f"RUBRİK: {rubric.version}\n"
        f"KURALLAR:\n{instructions}\n"
        f"GENEL NOTLAR:\n{guardrails}\n\n"
        f"GÖRÜŞME:\n{transcript}"
    )
    questions = build_decision_questions(rubric, variant)
    questions.append(
        {
            "type": "predicate",
            "name": "has_sufficient_evidence",
            "instructions": (
                "Transkript, en az bir empati boyutunu güvenilir biçimde "
                "puanlamak için yeterli kanıt içeriyor mu?"
            ),
            "criteria": {
                "true": "Yeterli kanıt var.",
                "false": "Kanıt yok veya çok zayıf.",
            },
        }
    )
    return {
        "model": {"providerID": provider_id, "id": model_id},
        "input": [{"type": "text", "text": evidence}],
        "questions": questions,
    }
