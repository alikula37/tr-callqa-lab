# Phase 12 — v0.1.7 expanded sample

## What changed

- Main sample expanded from 40 to **120 clean/defect pairs** (240 calls, seed 2026).
- Each defect type has **24 pairs**; all 14 scenarios are represented.
- Decision models + rule layer were run on the full 120 pairs.
- Local 4B was **not** expanded: CPU inference would take hours; it remains a 40-pair subset and is labeled as such.

## Results

| Strategy | 40 pairs | 120 pairs | 95% CI (120) |
|---|---:|---:|---:|
| Gemini | 39/40 | **115/120** | 90.6–98.2% |
| Jev | 37/40 | **111/120** | 86.4–96.0% |
| Mean (Gemini+Jev) | 39/40 | **114/120** | 89.5–97.7% |
| Mean + rule compliance | 40/40 | **120/120** | 96.9–100% |

- Compliance alone: **50/120**; 0/120 clean flags.
- Overlap: 6 only rule, 70 only judge, 44 both, 0 neither.
- The larger sample confirms the 40-pair pattern and narrows confidence intervals.
- The mean ensemble still does not beat the best single model; its value is vendor independence and covering individual blind spots.

## Dashboard

- New **120 Çift** tab with single-vs-hybrid bars, overlap, by-defect table, and 40-vs-120 confidence intervals.
- Overview now uses the 120-pair main sample; the 40-pair local 4B result is explicitly labeled as a subset.
- Guided tour, pitch, Q&A, and demo flow updated.

## Limits

- Synthetic data and generator rules only; no human validation.
- 0/120 clean flags is not a real clean-only false-positive estimate.
- No licensed call-center audio; 9B remains a one-pair CPU smoke test.
