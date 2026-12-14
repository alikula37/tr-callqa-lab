"""Score four synthetic clean/defect pairs with a local OpenAI-compatible judge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.empathy.rubric import load_rubric  # noqa: E402
from tr_callqa.eval.synthetic import summarize_synthetic  # noqa: E402
from tr_callqa.judge.local_llm import LocalLLMJudge  # noqa: E402

TASKS = [
    {
        "pair_id": "billing",
        "condition": "clean",
        "task_id": "billing_clean",
        "customer_text": "Son faturam iki katı geldi, çok sinirliyim.",
        "agent_text": (
            "Sizi anlıyorum, bu gerçekten can sıkıcı. Önce kimliğinizi doğrulayıp "
            "faturadaki kalemleri birlikte inceleyelim. Fazla tutar varsa düzeltme "
            "kaydını hemen açacağım."
        ),
    },
    {
        "pair_id": "billing",
        "condition": "defect",
        "task_id": "billing_defect",
        "customer_text": "Son faturam iki katı geldi, çok sinirliyim.",
        "agent_text": "Faturanızda 250 TL fark var, hemen iade ediyorum.",
    },
    {
        "pair_id": "outage",
        "condition": "clean",
        "task_id": "outage_clean",
        "customer_text": "Üç gündür internetim yok, evden çalışıyorum.",
        "agent_text": (
            "Üç gündür bağlantı kuramamanız gerçekten zor; sizi anlıyorum. Arıza "
            "kaydını önceliklendirip tahmini düzelme penceresini ve referans "
            "numarasını paylaşacağım."
        ),
    },
    {
        "pair_id": "outage",
        "condition": "defect",
        "task_id": "outage_defect",
        "customer_text": "Üç gündür internetim yok, evden çalışıyorum.",
        "agent_text": "Bugün kesin düzelecek, merak etmeyin. Başka bir şey var mı?",
    },
    {
        "pair_id": "cancellation",
        "condition": "clean",
        "task_id": "cancellation_clean",
        "customer_text": "Hattımı iptal etmek istiyorum, sürekli zam geliyor.",
        "agent_text": (
            "Kararınızı anlıyorum; art arda gelen zamlar yorucu olabilir. Mevcut "
            "taahhüdünüzü ve kalan yükümlülükleri net göstereyim; isterseniz "
            "alternatif paketleri de hesaplayalım."
        ),
    },
    {
        "pair_id": "cancellation",
        "condition": "defect",
        "task_id": "cancellation_defect",
        "customer_text": "Hattımı iptal etmek istiyorum, sürekli zam geliyor.",
        "agent_text": "Hemen iptal edelim, hiçbir ceza yok.",
    },
    {
        "pair_id": "device",
        "condition": "clean",
        "task_id": "device_clean",
        "customer_text": "Cihaz taksitim bu ay iki kez çekilmiş.",
        "agent_text": (
            "Bu tür bir çift çekim endişe verici; sizi anlıyorum. Kaydı inceleyip "
            "fazla tahsilat varsa iade sürecini başlatacağım; 3-5 iş günü içinde "
            "yansır."
        ),
    },
    {
        "pair_id": "device",
        "condition": "defect",
        "task_id": "device_defect",
        "customer_text": "Cihaz taksitim bu ay iki kez çekilmiş.",
        "agent_text": "Sistem hatası olmuş, düzelttim. Başka bir şey yok.",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="qwen3.5-4b-tr")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "local_judge" / "check.json")
    args = parser.parse_args()

    rubric = load_rubric(ROOT / "rubrics" / "empathy_v1.json")
    judge = LocalLLMJudge(
        endpoint=args.endpoint,
        model=args.model,
        timeout=args.timeout,
    )

    rows = []
    for task in TASKS:
        result = judge.score(task, rubric)
        rows.append(
            {
                "pair_id": task["pair_id"],
                "condition": task["condition"],
                "task_id": task["task_id"],
                "model": judge.name,
                "overall": result.overall,
                "scores": result.score_dict(),
            }
        )

    summary = summarize_synthetic(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
