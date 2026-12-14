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

## Audit fixes

The Phase 3–4 audit found measurement-layer problems; these are fixed in code and tests:

- Missing/NA dimensions are representable with a reason and renormalized weights.
- Defect labels are hidden from rater-facing JSONL to prevent priming.
- QWK/Cohen/ICC return `None` when agreement is mathematically undefined (constant scores).
- Human reliability uses ICC(2,k); judge-vs-human agreement uses CCC.
- ECE validates probabilities, returns `None` when empty, and is explicitly labeled binary.
- OpenCode scores are computed as the probability-weighted expectation; probabilities are validated.
- Decisions payload includes the rubric guardrails and an evidence-sufficiency predicate.
- E1 writes a run directory with dataset/prompt hashes, per-task errors, a registry, and explicit `status`/`valid_for_inference`.
- A malformed judge response quarantines that task instead of aborting the run.

## Open items

- A 40-pair full-call set and a 10-pair local 4B comparison are recorded in `docs/results/pair_judge_decision_v0.1.3.json` and `docs/results/pair_judge_local_vs_decision_v0.1.3.json`; self-consistency is 10 tasks × 3 repeats. Remaining: extend the local sweep to all 40 pairs and add semantic-stability variants. Human labels are optional external validation, not a prerequisite.
- Run a 9B-class judge on GPU or a larger host; Pusula-9B Q3 loads but is too slow on this CPU.
- Add bootstrap confidence intervals for QWK/ICC/MAE.
- Add a calibration split: fit isotonic on dev, report ECE on test.
- Add position/verbosity/sentiment bias probes.
- Do not describe synthetic judge results as E1 human validity; human labels remain a separate external validation gate.
