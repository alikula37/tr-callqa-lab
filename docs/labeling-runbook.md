# Empathy labeling runbook

## Goal

Collect the first human gold set for `empathy_v1` so E1 can compare a judge to humans instead of to another model.

## Batch

```bash
python scripts/create_labeling_batch.py --n-calls 40 --seed 14 --shared 10
```

Outputs in `data/processed/labeling_batch_v1/`:

- `tasks_rater_a.jsonl` — rater A's unique tasks
- `tasks_rater_b.jsonl` — rater B's unique tasks
- `tasks_shared.jsonl` — both raters score these for calibration
- `analysis_truth.jsonl` — hidden defects; **never show to raters**
- `batch_manifest.json` — counts, seed, rubric version

The JSONL has `customer_text`, `agent_text`, `context`, `transcript`, `scenario`, `domain`. Defect labels are deliberately absent.

## Time

About 2–3 minutes per response task. A 40-call batch yields roughly 150 tasks; split between two raters plus 10 shared, expect 1.5–2.5 hours each including calibration.

## Protocol

1. Read `docs/annotation-guide.md` and `rubrics/empathy_v1.json`.
2. Both raters score `tasks_shared.jsonl` independently.
3. Run `scripts/validate_annotations.py` on the shared annotations.
4. Run `scripts/compute_agreement.py`; target ICC ≥ 0.75 and QWK ≥ 0.70.
5. If agreement is below target, revise anchors/examples, then re-calibrate on new shared tasks.
6. Only then score the unique rater files.
7. Adjudicate disagreements ≥ 2 points on a dimension with a third reviewer; keep original scores.
8. Store annotations outside git (or in the approved internal location).

## Evidence

Every scored dimension must have `evidence_by_dimension[dimension]["quote"]` (or a task-level `evidence` fallback). If there is no evidence, put the dimension in `missing` with a reason such as `"kanıt yok"` or `"bu turda hata oluşmadı"`.

`repair` is N/A when no error/rupture occurred. Do not force a 0 or 4.

## Ethics

- Do not infer gender, age, accent, ethnicity, or health from text/voice.
- Take breaks; content can include anger/distress.
- Never put real customer data in this repository.
- Do not use the scores for employment decisions; this is a research/coaching pilot.

## Validation

```bash
python scripts/validate_annotations.py \
  --annotations data/processed/labeling_batch_v1/annotations_shared.jsonl \
  --require-evidence
```

Then:

```bash
python scripts/compute_agreement.py \
  --annotations data/processed/labeling_batch_v1/annotations_shared.jsonl \
  --out data/processed/labeling_batch_v1/agreement_shared.json
```

E1 with human labels:

```bash
python scripts/run_e1_judge_validation.py \
  --tasks data/processed/labeling_batch_v1/tasks_shared.jsonl \
  --human data/processed/labeling_batch_v1/annotations_shared.jsonl \
  --judge opencode --provider opencode-go --model gemini-decision-1
```

The E1 output is `valid_for_inference=false` until at least two raters, a reliability gate, and at least 10 paired tasks are present.
