# Results and raw data index

This directory is tracked so the synthetic experiment is auditable without rerunning every model. Everything here is **synthetic or public read speech**; no customer calls or PII.

## Raw synthetic data

| File | Rows | What it is |
|---|---:|---|
| [`synthetic_pairs_v1.jsonl`](synthetic_pairs_v1.jsonl) | 80 | 40 clean/defect pairs, seed 14; 8 pairs per defect |
| [`synthetic_pairs_v2.jsonl`](synthetic_pairs_v2.jsonl) | 240 | 120 clean/defect pairs, seed 2026; 24 pairs per defect |
| [`synthetic_pairs_v2_manifest.json`](synthetic_pairs_v2_manifest.json) | — | Counts, seed, defect/scenario distribution |
| [`asr_samples_manifest.json`](asr_samples_manifest.json) | 8 | Public read-speech references; audio is not committed |

Each pair row is one call (`clean` or `defect`) with full turns, scenario, defect type and seed.

## Raw judge rows

| File | Rows | What it is |
|---|---:|---|
| [`expanded_decision_120pairs_v0.1.7_rows.jsonl`](expanded_decision_120pairs_v0.1.7_rows.jsonl) | 480 | 120 pairs × 2 conditions × Gemini/Jev |
| [`pair_judge_decision_v0.1.3_rows.jsonl`](pair_judge_decision_v0.1.3_rows.jsonl) | 160 | 40 pairs × 2 conditions × 2 decision models |
| [`pair_judge_local_40pairs_v0.1.5_rows.jsonl`](pair_judge_local_40pairs_v0.1.5_rows.jsonl) | 80 | 40 pairs × 2 conditions, local 4B |
| [`self_consistency_decision_models_v0.1.3_rows.jsonl`](self_consistency_decision_models_v0.1.3_rows.jsonl) | 60 | 10 tasks × 3 repeats × 2 models |
| [`prompt_stability_decision_models_v0.1.3_rows.jsonl`](prompt_stability_decision_models_v0.1.3_rows.jsonl) | 40 | 10 tasks × 2 variants × 2 models |
| [`temperature_stability_local_4b_v0.1.5_rows.jsonl`](temperature_stability_local_4b_v0.1.5_rows.jsonl) | 12 | Local 4B, temperature 0.7 |

## Summaries

- [`expanded_decision_120pairs_v0.1.7.json`](expanded_decision_120pairs_v0.1.7.json) — main 120-pair result.
- [`hybrid_judges_v0.1.6.json`](hybrid_judges_v0.1.6.json) — 40-pair 3-model hybrid.
- [`pair_judge_local_vs_decision_40pairs_v0.1.5.json`](pair_judge_local_vs_decision_40pairs_v0.1.5.json) — 40-pair local/decision comparison.
- [`asr_baseline_large_v3_turbo_v0.1.4.json`](asr_baseline_large_v3_turbo_v0.1.4.json) and [`asr_baseline_large_v3_turbo_8k_v0.1.4.json`](asr_baseline_large_v3_turbo_8k_v0.1.4.json) — wideband and 8 kHz ASR.
- [`compliance_v0.1.3.json`](compliance_v0.1.3.json) — rule-based compliance summary.

All summaries carry `valid_for_inference: false`.

## Not committed

- **Raw ASR audio** and **model weights** are large or license-sensitive. Regenerate audio with `scripts/prepare_asr_samples.py`; model paths are documented in `docs/local-judge.md`.
- Generated working directories (`results/`, `data/processed/`) are gitignored. The files above are the tracked copies used by the report and dashboard.

## Reproduce

```bash
python scripts/generate_synthetic_pairs.py --n-pairs 120 --seed 2026 --out data/processed/synthetic_pairs_v2
python scripts/evaluate_expanded_experiment.py
python scripts/build_interview_dashboard.py
```

The 40-pair generation and hybrid commands are in `docs/hybrid-judges.md`.
