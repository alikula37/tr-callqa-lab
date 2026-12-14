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

Each critical criterion has its own `gate_min` (identity ≥ 3, compliance ≥ 3, resolution ≥ 2). A score below `gate_min`, or a critical criterion with missing evidence, sets `review_required=true`. A critical criterion marked **not applicable** does not fail the gate but reduces `coverage`. The overall score is not silently capped; the gate and coverage are explicit, and `display_label` becomes “inceleme gerekli” when the gate fails.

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

## Audit fixes

The Phase 5 audit found that the first gate passed partial verification and failed valid N/A cases, that the identity rule counted customer speech as verification, and that retrieval was ornamental. Fixed:

- Per-criterion `gate_min`; identity and compliance now require ≥ 3.
- `not_applicable` is distinct from `missing`; N/A does not fail the gate, missing evidence does.
- `coverage` and `display_label` are emitted with the score.
- Identity verification is role-aware and order-aware: only agent speech counts, and disclosure before verification is flagged.
- Customer utterances no longer count as verification.
- Commitment/campaign/KVKK checks use the current turn plus prior agent disclosures, reducing context stickiness.
- Injected `wrong_policy` claims are detected.
- Flags report `retrieval_support`, corpus hash, policy version, and retriever config.
- BM25 adds Turkish suffix stripping, diacritic folding, stopwords, `top_k` validation, and abstention on out-of-scope queries.
- `results/` is gitignored; the compliance default path no longer collides with E5 steering.
- The checker supports `--fail-on-review` for CI.

## Scenario expansion and current baseline

The scenario set now covers 14 telecom/accessibility situations, including roaming, SIM loss, payment arrangement, fair usage, device warranty, e-invoice, complaint escalation, and vulnerable customers.

200-call run, seed 14:

- clean-call false positives: **0/123**
- clean task false positives: **0/426**
- injected `missing_verification` recall: **20/21**
- injected `wrong_policy` recall: **15/16**

Tracked in `docs/results/compliance_v0.1.3.json`. Historical six-scenario results remain in `compliance_v0.1.0.json`.

## Open items

- LLM claim-level compliance judge with policy citations.
- Retrieval evaluation: recall@k, precision@k, citation faithfulness.
- Policy corpus versioning and hash in the registry.
- Per-claim calibration (Brier/ECE) and risk–coverage.
- Native Turkish QA review of the scorecard weights and anchors.
- Separate empathy, resolution, and compliance in the final composite; do not hide critical failures in a weighted average.
