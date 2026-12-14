# Phase 5 — QA scorecard and compliance RAG

## What

- `rubrics/qa_v1.json`: eight QA criteria, weights, critical gates, 0–4 anchors.
- `src/tr_callqa/qa/scorecard.py`: loading, weighted scoring, critical failures.
- `data/policies/telecom_policies.yaml`: synthetic, generic telecom policy corpus.
- `src/tr_callqa/rag/retriever.py`: dependency-free BM25 retriever.
- `src/tr_callqa/rag/compliance.py`: transparent rule-based compliance baseline.
- `scripts/check_compliance.py`: batch reports over tasks or calls.

## Why

Empathy is not the whole job. A response can be warm and still miss identity verification, hide a commitment term, or promise a refund that policy does not allow. The QA scorecard separates empathy from resolution and compliance, and the critical gate forces human review when a high-risk item fails.

## Criteria

| Criterion | Weight | Critical |
|---|---:|---|
| Opening and identification | 0.08 | no |
| Identity verification | 0.15 | **yes** |
| Needs discovery | 0.10 | no |
| Accuracy and resolution | 0.22 | **yes** |
| Compliance and disclosures | 0.17 | **yes** |
| Empathy and professionalism | 0.12 | no |
| Conversation control | 0.08 | no |
| Closing and next steps | 0.08 | no |

A critical score below 2.0, or a missing critical criterion, sets `review_required=true`. The overall score is not silently capped; the gate is explicit.

## Compliance baseline

The rule-based checker is deliberately simple and auditable. It flags:

- account context without identity verification,
- commitment terms without cancellation/early-exit terms,
- campaigns without conditions,
- personal-data/recording mentions without disclosure,
- prohibited claims such as “ceza yok” or “her koşulda garanti”,
- refunds without a timeline or case reference.

It is not a legal auditor. The next step is a claim-level LLM judge with retrieved policy citations and `{supported, contradicted, not_verifiable}` decisions.

## Verification

```bash
python -m pytest -q
python scripts/generate_calls.py --n 6 --out /tmp/calls
python scripts/export_annotation_tasks.py --calls /tmp/calls/calls.jsonl --out /tmp/tasks.jsonl
python scripts/check_compliance.py --input /tmp/tasks.jsonl --kind tasks
```

## Open items

- LLM claim-level compliance judge with policy citations.
- Retrieval evaluation: recall@k, precision@k, citation faithfulness.
- Policy corpus versioning and hash in the registry.
- Per-claim calibration (Brier/ECE) and risk–coverage.
- Native Turkish QA review of the scorecard weights and anchors.
- Separate empathy, resolution, and compliance in the final composite; do not hide critical failures in a weighted average.
