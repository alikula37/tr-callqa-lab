# Phase 4 — judge adapters, calibration, and E1

## What

- `src/tr_callqa/judge/base.py`: `JudgeScore`, `JudgeResult`, `JudgeBackend`.
- `src/tr_callqa/judge/prompt.py`: text prompt and OpenCode `decisions` payload.
- `src/tr_callqa/judge/mock.py`: deterministic mock judge.
- `src/tr_callqa/judge/local_llm.py`: OpenAI-compatible local judge (Ollama/llama.cpp).
- `src/tr_callqa/judge/opencode_decisions.py`: OpenCode `generate/decisions` adapter.
- `src/tr_callqa/eval/calibration.py`: ECE, Brier, reliability curve, risk–coverage, isotonic PAVA.
- `src/tr_callqa/eval/registry.py`: SQLite experiment registry.
- `scripts/run_e1_judge_validation.py`: E1 runner with human-pair metrics.

## Why

The judge must be an instrument, not a vibe. OpenCode's `decisions` endpoint returns probability-weighted scores and confidence, which is a better fit for the rubric than free-form JSON. The local adapter keeps a controlled, reproducible fallback.

## E1 protocol

1. Use `scripts/export_annotation_tasks.py` to create response-level tasks.
2. Human raters score them with `rubrics/empathy_v1.json`; compute QWK/ICC with `scripts/compute_agreement.py`.
3. Run the judge on the same tasks.
4. Compare judge overall vs mean human overall:
   - MAE, bias, QWK, ICC(2,1), Pearson
   - ECE for "within 0.5 points" and confidence coverage
5. Report per-dimension QWK, not only the overall score.
6. Freeze the prompt hash, model ID, and task set before looking at results.

## Commands

```bash
python scripts/run_e1_judge_validation.py --judge mock
python scripts/run_e1_judge_validation.py \
  --judge opencode --provider opencode-go --model <model-id> \
  --human data/processed/annotations.jsonl
```

The mock run is a plumbing check. Its QWK is not evidence.

## Open items

- Run the OpenCode adapter on a small task set and record model, prompt hash, and cost.
- Run a local 3B/4B judge on the same set; compare calibration and bias.
- Add bootstrap confidence intervals for QWK/ICC/MAE.
- Add a calibration split: fit isotonic on dev, report ECE on test.
- Add position/verbosity/sentiment bias probes.
- Do not report E1 numbers until the human labels exist.
