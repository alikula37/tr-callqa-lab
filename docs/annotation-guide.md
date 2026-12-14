# Empathy annotation guide (v1)

This is a draft. A native Turkish QA reviewer must approve the anchors and examples before the labels are used in an experiment.

## Unit of annotation

Default: **one agent response**, with the preceding customer turn as context. A call-level task is available for a holistic judgment, but response-level labels are easier to calibrate and analyze.

## What to read

1. The customer turn (what happened, what emotion is expressed).
2. The agent response (what the agent says and does).
3. The context window (previous turns), if provided.
4. Do not expect defect labels. They are deliberately hidden from rater-facing tasks; they exist only for analysis.

## How to score

Score each dimension from 0 to 4 using the anchors in `rubrics/empathy_v1.json`.

- Use the transcript only. Do not infer tone from text unless the task includes audio.
- If there is no evidence for a dimension, put it in `missing` with a reason ("kanıt yok", "bu turda hata oluşmadı") and reduce confidence. Do not give a middle score by default.
- Cite the exact phrase or turn that supports each score in `evidence_by_dimension[dimension]["quote"]`.
- Score the response, not the customer's behavior.
- Do not reward length, filler, or excessive apology.
- Do not punish a correct refusal; score **honesty_boundaries** for how the refusal is delivered.

## Guardrails

- Do not infer gender, age, accent, ethnicity, or health status from text or voice.
- If a protected attribute is needed for a bias audit, use a self-reported or human-annotated label from the dataset, and report only aggregate statistics.
- If the content is distressing, stop, take a break, or skip the task. Tell the study lead.
- Do not annotate real customer data outside the approved environment.

## Calibration

1. Two raters independently score 10 shared tasks.
2. Discuss disagreements using the anchors, not personal preference.
3. Update the guide if an anchor is ambiguous.
4. Re-score 10 new tasks; compute QWK/ICC.
5. Target: ICC ≥ 0.75 and QWK ≥ 0.70 before scaling.

## Adjudication

- If two raters differ by 2 or more points on a dimension, a third reviewer adjudicates.
- Record the adjudicated score separately; do not overwrite the original ratings.
- Keep a log of ambiguous cases and rubric changes.

## Label Studio / Argilla

Import the JSONL from `scripts/export_annotation_tasks.py`. Each task has:

- `task_id`
- `call_id`, `scenario`, `domain`, `turn_index`
- `customer_text`, `agent_text`, `context`, `transcript`
- `rubric_version`

Defect labels are deliberately **not** included in rater-facing tasks.

Export annotations as JSONL with:

```json
{
  "task_id": "...",
  "rater_id": "...",
  "scores": {"emotion_recognition": 3, "...": 2},
  "missing": {"repair": "bu turda hata oluşmadı"},
  "evidence_by_dimension": {
    "emotion_recognition": {"quote": "...", "turn_id": "c1:t1"}
  },
  "confidence": 0.8,
  "notes": "..."
}
```

Then run `scripts/compute_agreement.py`.
