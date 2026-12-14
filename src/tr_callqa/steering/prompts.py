"""Prompt builders for E2 (prompt) and E3 (RAG)."""

from __future__ import annotations

BASELINE_SYSTEM = (
    "Sen Türkçe bir çağrı merkezi temsilcisisin. Müşterinin talebini anla, "
    "kısa ve net yanıt ver, gerekli adımı söyle."
)

EMPATHY_SYSTEM = (
    "Sen Türkçe bir çağrı merkezi temsilcisisin. Yanıt vermeden önce müşterinin "
    "duygusunu tanı, duyguyu kabul et ve somut bir sonraki adıma bağla. "
    "Sıcak ama profesyonel ol. Sahte empati, boş vaat, aşırı özür ve "
    "yapamayacağın şeyi vaat etme. Kısa tut: en fazla 4 cümle."
)


def build_response_prompt(
    task: dict,
    system_prompt: str,
    exemplars: list[dict] | None = None,
) -> str:
    parts = [
        system_prompt,
        f"MÜŞTERİ:\n{task.get('customer_text', '')}",
    ]
    if task.get("context"):
        parts.append(f"ÖNCEKİ BAĞLAM:\n{task['context']}")
    if exemplars:
        examples = []
        for exemplar in exemplars:
            examples.append(
                f"Müşteri: {exemplar.get('customer', '')}\n"
                f"İyi yanıt: {exemplar.get('response', '')}"
            )
        parts.append("EMPATİ ÖRNEKLERİ:\n" + "\n\n".join(examples))
    parts.append("AJAN YANITI (yalnızca tek bir yanıt yaz):")
    return "\n\n".join(parts)
