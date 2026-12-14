# Hybrid judge evaluation (v0.1.7)

Question: the three judges fail on different pairs. Can we combine them so one covers another's blind spot?

## Setup

- Same **40 synthetic clean/defect pairs** (80 tasks) as the single-model comparison.
- Three base judges: local Qwen3.5-4B, Gemini Decision 1, Jev 1.14.
- Fixed strategies, no per-pair tuning. Development/test halves are pairs 0–19 and 20–39.
- Compliance is the repository's rule-based checker (identity verification, prohibited claims, missing commitment/campaign terms).

## Single models

| Model | Detected | Delta |
|---|---:|---:|
| Local Qwen3.5-4B | 30/40 | 0.431 |
| Gemini Decision 1 | 39/40 | 0.403 |
| Jev 1.14 | 37/40 | 0.470 |

## Score ensembles

| Strategy | Detected | Dev / test | Delta | Missed |
|---|---:|---:|---:|---|
| Mean of 3 | **39/40** | 19/20 · 20/20 | 0.435 | `pair_0000` |
| Median of 3 | 38/40 | 19/20 · 19/20 | 0.400 | `pair_0000`, `pair_0027` |
| Decision-heavy (0.2/0.4/0.4) | 39/40 | 19/20 · 20/20 | 0.436 | `pair_0000` |
| Local + Gemini | 39/40 | 19/20 · 20/20 | 0.417 | `pair_0000` |
| Local + Jev | 37/40 | 19/20 · 18/20 | 0.451 | `pair_0000`, `pair_0027`, `pair_0032` |
| Gemini + Jev | 39/40 | 19/20 · 20/20 | 0.437 | `pair_0000` |
| Dimension mean | 39/40 | 19/20 · 20/20 | 0.435 | `pair_0000` |
| Policy-dimension route | 38/40 | 19/20 · 19/20 | 0.429 | `pair_0000`, `pair_0027` |
| Z-score mean | 39/40 | 19/20 · 20/20 | not comparable | `pair_0000` |

The mean ensemble **covers all 3 Jev misses and 9 of 10 local misses**; only `pair_0000` remains. It does not beat Gemini on raw count (both 39/40), but it is less dependent on one vendor's blind spot.

## Votes and triage

| Rule | Result |
|---|---:|
| Majority (2/3) | **37/40** — worse than the best single model |
| Any model (triage ceiling) | **40/40** — not a deployable score |
| All three agree | **29/40** auto |
| Split decision | **11/40** human review |
| All three miss | **0/40** |

Naive majority voting is not the answer: two weaker models can outvote the strongest one. The useful workflow is **consensus + human review**, not majority rule.

## Compliance layer and union

Compliance alone detects **16/40** pairs: **7/8** missing verification, **8/8** wrong policy, **1/8** overtalk. It flags **0/40** clean calls in this set. It does not detect empathy, premature-close, or most overtalk defects; the judges are still needed.

| Union | Detected | Clean flags |
|---|---:|---:|
| 3-model mean + compliance | **40/40** | **0** |
| Gemini + compliance | **40/40** | **0** |
| Jev + compliance | **40/40** | **0** |
| Local 4B + compliance | 37/40 | 0 |

The mean ensemble's only miss, `pair_0000`, is a `missing_verification` defect; the compliance rule catches it. This is the system-level result: **model ensemble for empathy + rule layer for verification/policy + human review for disagreement**.

## What this does and does not show

- It shows the judges' errors are complementary and a rule layer can close a specific verification gap.
- It does **not** show 40/40 on real calls. The compliance rules and the defects come from the same synthetic generator; this is a controlled signal test.
- It does **not** estimate clean-only false positives. The 0/40 clean flags are within the paired synthetic set; a real clean-only test is still required.
- It does **not** make a 3-model ensemble better than the best single model on raw count. Gemini + compliance is already 40/40. The ensemble's value is vendor independence and robustness when a model is unavailable or changes.
- Human review remains part of the recommended design for split decisions.

## Expanded sample (120 pairs)

The experiment was repeated on **120 pairs / 240 calls** (seed 2026; 24 pairs per defect), with the two decision models and the rule layer. The local 4B was not expanded because CPU inference is too slow; it remains the 40-pair subset.

| Strategy | 40 pairs | 120 pairs | 95% CI (120) |
|---|---:|---:|---:|
| Gemini | 39/40 | **115/120** | 90.6–98.2% |
| Jev | 37/40 | **111/120** | 86.4–96.0% |
| Mean | 39/40 | **114/120** | 89.5–97.7% |
| Mean + compliance | 40/40 | **120/120** | 96.9–100% |

Compliance alone: 50/120; 0/120 clean flags. Overlap: 6 only rule, 70 only judge, 44 both, 0 neither. The larger sample confirms the pattern: the mean does not beat the best single model, but the rule layer closes the remaining verification/policy gap. The same synthetic-generator caveat applies.

## Reproduce

```bash
python scripts/generate_synthetic_pairs.py --n-pairs 40 --seed 14
python scripts/evaluate_hybrid_judges.py
python scripts/build_interview_dashboard.py
```

Expanded 120-pair run:

```bash
python scripts/generate_synthetic_pairs.py --n-pairs 120 --seed 2026 --out data/processed/synthetic_pairs_v2
# run Gemini and Jev on the 240 tasks, then:
python scripts/evaluate_expanded_experiment.py
python scripts/build_interview_dashboard.py
```

Artifact: `docs/results/hybrid_judges_v0.1.6.json` (40-pair) and `docs/results/expanded_decision_120pairs_v0.1.7.json` (120-pair).
