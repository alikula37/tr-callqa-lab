# Phase 6 — steering experiments

## What

- `src/tr_callqa/steering/prompts.py`: baseline and empathy-aware system prompts.
- `src/tr_callqa/steering/generator.py`: mock, local OpenAI-compatible, and OpenCode text generators.
- `src/tr_callqa/steering/compare.py`: paired condition comparison (wins/ties/losses, mean delta).
- `src/tr_callqa/steering/exemplars.py`: synthetic empathy exemplar retrieval for E3.
- `src/tr_callqa/steering/preferences.py`: DPO/ORPO preference-pair builder.
- `src/tr_callqa/steering/activation.py`: contrastive direction, alpha steering, dose–response.
- `scripts/run_e2_prompt_steering.py`: baseline vs empathy prompt.
- `scripts/run_e3_rag_steering.py`: baseline vs empathy prompt + retrieved exemplars.
- `scripts/build_preference_pairs.py`: E2/E3 responses → preference JSONL.
- `data/exemplars/empathy_examples.yaml`: six synthetic Turkish exemplars.

## E2 — prompt

Same task, two system prompts, same generator and judge. Report:

- mean empathy overall per condition,
- paired win/tie/loss,
- mean delta,
- per-dimension means.

The mock generator/judge run is a **plumbing check**. It cannot show a treatment effect because the mock judge is task-keyed, not text-keyed.

## E3 — RAG

Retrieve two synthetic empathy exemplars by BM25 over the customer query and add them to the empathy prompt. Compare `baseline` vs `rag` with the same harness. The next step is a gold query→exemplar set and retrieval recall@k.

## E4 — preferences

`build_preference_pairs.py` pairs `baseline` and `empathy`/`rag` responses when the treatment wins by at least `--min-margin` (default 0.5). The output is JSONL with `prompt`, `chosen`, `rejected`, `margin`.

Training is intentionally not run in CI. On a GPU/Colab:

- QLoRA/DPO on a 3B–7B Turkish-capable model,
- held-out evaluation with the empathy rubric and the compliance gate,
- report a non-inferiority margin for compliance.

Do not train on the current rule flags until their precision is measured on human labels.

## E5 — activation steering

`activation.py` implements the model-independent math:

1. collect paired hidden states for empathetic vs neutral responses,
2. compute a normalized difference-in-means direction,
3. apply `h + α·v` at inference,
4. sweep α and record the empathy/helpfulness/compliance trade-off.

A model-specific runner (Transformers hooks on a 3B model) is intentionally out of CI; it needs a GPU and a fixed model digest.

## Verification

```bash
python -m pytest -q
python scripts/generate_calls.py --n 4 --out /tmp/calls
python scripts/export_annotation_tasks.py --calls /tmp/calls/calls.jsonl --out /tmp/tasks.jsonl
python scripts/run_e2_prompt_steering.py --tasks /tmp/tasks.jsonl --judge mock --generator mock --limit 6
python scripts/run_e3_rag_steering.py --tasks /tmp/tasks.jsonl --judge mock --generator mock --limit 6
python scripts/build_preference_pairs.py --responses results/E2_prompt/responses.jsonl
```

## Local judge candidates

Research notes and download plan: [`docs/local-judge.md`](local-judge.md).

Priority for a 6 GB GPU:

1. Qwen3.5-4B Turkish SFT Q4_K_M (~2.7 GB) — primary.
2. Kumru-2B Q4_K_M (~1.5 GB) — fast fallback.
3. Pusula-9B Q3_K_M (~4.7 GB) — 9B class, tight fit.
4. KTS-Bilge-9B-Sohbet Q4_K_M (~6 GB) — partial offload, license review.

Bilge-9B-base is gated and is a base model, not a drop-in judge.

## Open items

- Run E2/E3 with a real local or OpenCode generator and judge on a frozen split.
- Add cluster bootstrap by `call_id`, not task-level independence.
- Add a human-adjudicated primary endpoint; do not optimize the rule flags.
- Build a gold query→exemplar set and measure retrieval recall@k.
- Implement the model-specific E5 runner and a norm-matched random-direction control.
- Keep the compliance gate as a hard constraint, not a weighted term.
