# Phase 10 — v0.1.5 completion

## What changed

- **Local 4B full 40-pair sweep** (80 tasks): detection **30/40**, mean delta **0.431**.
- Same tasks: Gemini **39/40** (delta **0.403**), Jev **37/40** (delta **0.470**).
- Local-vs-Gemini mean absolute difference **0.327** (Spearman **0.608**); local-vs-Jev **0.436** (Spearman **0.623**).
- **0/40** pairs were missed by all three models; 29 were detected by all, 11 only by decision models.
- Local by defect: **8/8** `missing_empathy`, **7/8** `missing_verification`, **7/8** `premature_close`, **5/8** `overtalk`, **3/8** `wrong_policy`.
- **Temperature sensitivity** for the local 4B: 0.7 vs 0.0 on 12 tasks (five complete pairs) gives mean absolute difference **0.250**, max **0.600**, Spearman **0.676**, and **3/15** failed attempts.
- Self-contained interview dashboard: `docs/interview-dashboard.html`, rebuilt with `scripts/build_interview_dashboard.py`.

## Findings

- The 4B has a larger mean delta than Gemini (0.431 vs 0.403) but detects fewer pairs (30/40 vs 39/40). Report detection rate and agreement, not just mean delta.
- Temperature 0.7 is much less stable than prompt paraphrases (0.25 vs 0.02–0.05 mean movement) and can break the output schema or the container. Temperature 0.0 remains the judging setting.
- `wrong_policy` is still the weakest defect for the 4B (3/8), confirming that compliance must stay rule-based.

## Limits

- Synthetic ground truth and model-to-model only; no human validation.
- Five temperature pairs and five prompt-stability pairs are probes, not full stability guarantees.
- Pusula-9B remains a one-pair smoke test; CPU inference is too slow on this host.
- Licensed call-center ASR and human labels are still external blockers (see `docs/open-blockers.md`).
