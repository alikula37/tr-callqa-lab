# Phase 3 — empathy rubric and annotation

## What

- `rubrics/empathy_v1.json`: eight dimensions, 0–4 anchors, weights, Turkish instructions.
- `src/tr_callqa/empathy/rubric.py`: loading and validation.
- `src/tr_callqa/empathy/annotation.py`: response-level and call-level tasks, per-dimension missing/evidence records, rater-facing export that hides defects.
- `src/tr_callqa/empathy/metrics.py`: quadratic weighted kappa, Cohen's kappa, ICC(2,1), pairwise QWK.
- `scripts/export_annotation_tasks.py`: JSONL export for Label Studio/Argilla.
- `scripts/compute_agreement.py`: QWK/ICC report.
- `docs/annotation-guide.md`: rater instructions.

## Dimensions

| Dimension | Weight | What it measures |
|---|---:|---|
| `emotion_recognition` | 0.10 | Recognizing and naming the customer's emotion |
| `validation` | 0.15 | Accepting and validating the feeling |
| `compassionate_tone` | 0.15 | Warm, respectful, professional tone |
| `actionable_care` | 0.20 | Turning empathy into a concrete, owned action |
| `personalization` | 0.10 | Using the customer's context, not a script |
| `honesty_boundaries` | 0.15 | Compassionate honesty; no empty promises |
| `repair` | 0.05 | Owning and fixing a mistake |
| `cultural_appropriateness` | 0.10 | Turkish register, politeness, indirectness |

## Why

Empathy is the construct the project wants to measure and steer. Without a rubric, "empathy" collapses into politeness, verbosity, or sycophancy. The rubric forces evidence, separates dimensions, and makes disagreement measurable.

## Labeling batch

`scripts/create_labeling_batch.py` creates a rater-facing batch with hidden defects:

```bash
python scripts/create_labeling_batch.py --n-calls 40 --seed 14 --shared 10
```

v1 batch: 40 calls, 157 response tasks, 10 shared calibration tasks, 73/74 unique tasks per rater. See `docs/labeling-runbook.md`. Labels are pending; the E1 runner stays `valid_for_inference=false` until two raters and a reliability gate exist.

## Verification

```bash
python scripts/generate_calls.py --n 4 --audio-mode none
python scripts/export_annotation_tasks.py --mode response
python -m pytest -q
```

The export produces one task per agent response, with the preceding customer turn, scenario, domain, and defects.

## Open items

- Native Turkish QA review of every anchor and example.
- 100–150 human labels; two raters on at least 30 tasks.
- Adjudication workflow and rater training.
- Power analysis for the planned effect size.
- Decide whether call-level or response-level is the primary unit.
- Pilot the missing/NA flow: `repair` should be N/A when no rupture occurred.
- Run EFA/CFA and weight-sensitivity before freezing the composite.
- Native review of fake empathy, compassionate refusal, and over-apology anchors.
- Add examples of "fake empathy" and "compassionate refusal" to the guide.
