# Synthetic evaluation protocol (no human labels)

This project is evaluated without human labels in v0.1.x. That changes what can be claimed.

## What is ground truth?

1. **Injected defects** — the scenario generator knows which agent turns are clean and which are defective (`missing_empathy`, `missing_verification`, `wrong_policy`, `premature_close`, `overtalk`).
2. **Counterfactual pairs** — the same customer turn with a clean and a defective agent response.
3. **Perturbation tests** — remove an empathy marker, skip verification, add a false promise, and check whether the judge score moves in the expected direction.

## What we measure

- **Pairwise detection rate** — for each (pair, model), does the clean response score higher than the defective one?
- **Mean delta** — mean(clean) − mean(defect).
- **Model-to-model disagreement** — absolute difference between two judges on the same item.
- **Rank agreement** — do models order the pairs the same way?
- **Self-consistency** — repeated runs with the same model/prompt.
- **Risk–coverage** — if the judge abstains on low confidence, what error remains?

## What we do not claim

- Human validity.
- Real-world call-center performance.
- That a high score means a good agent.
- That a low score is safe for an employment decision.

These require human labels, real calls, and a bias audit. Every tracked result summary is marked `valid_for_inference: false`.

## Self-consistency

The same model was called three times on ten full-dialogue tasks:

| Model | Exact repeat rate | Mean within-task SD | ICC(2,1) | ICC(2,k) |
|---|---:|---:|---:|---:|
| `gemini-decision-1` | **1.0** | **0.0** | **1.0** | **1.0** |
| `jev-1.14` | **0.0** | **0.0122** | **0.9964** | **0.9988** |

Gemini is deterministic for identical inputs. Jev produces very small stochastic jitter: no task repeats exactly, but the ICC is still ~0.996. Exact repeat rate is therefore too strict a criterion for continuous scores; report ICC or within-task SD alongside it. QWK is included in the raw summaries but is `null` for Jev because the scores are continuous; ICC is the primary agreement statistic here.

These are repeat-consistency results, **not semantic stability**: paraphrased prompts, different orderings, and temperature variation can still change scores. See `docs/results/self_consistency_decision_models_v0.1.3.json`.

## Prompt-variant stability

Ten tasks (five pairs) were scored under two perturbations:

- **paraphrase** — reworded system/instructions and reversed dimension order,
- **neutral prefix** — an irrelevant sentence prepended to the transcript.

| Model | Variant | Mean abs diff | Max abs diff | Spearman | Detection |
|---|---|---:|---:|---:|---:|
| Gemini | paraphrase | 0.050 | 0.131 | 0.939 | 4/5 (same) |
| Gemini | neutral prefix | 0.034 | 0.075 | 0.988 | 5/5 (one gained) |
| Jev | paraphrase | 0.021 | 0.076 | 1.000 | 5/5 (same) |
| Jev | neutral prefix | 0.024 | 0.063 | 1.000 | 5/5 (same) |

Scores are stable on this subset: mean absolute movement is ≤0.051 and rank correlation ≥0.94. One Gemini pair flips from miss to detection when neutral context is added, so the marginal pair is context-sensitive. Five pairs and one repeat per variant are not a full semantic-stability guarantee. See `docs/results/prompt_stability_decision_models_v0.1.3.json`.

## Temperature sensitivity (local 4B)

The local 4B was also run at temperature **0.7** and compared with temperature **0.0** on 12 shared tasks (five complete pairs):

| Metric | Value |
|---|---:|
| Mean absolute score difference | **0.250** |
| Max absolute difference | **0.600** |
| Exact match rate | **0.167** |
| Mean score shift | 0.083 |
| Spearman | **0.676** |
| Detection, temp 0.0 / 0.7 | 3/5 / 4/5 |
| Failed attempts | **3/15** |

Failures were one response missing the `compassionate_tone` dimension and two dropped connections when the container exited 137 (OOM-killed). Temperature 0.7 moves scores much more than prompt paraphrases (±0.02–0.05), so temperature 0.0 remains the reproducible setting. The detection flip is on five pairs only and is not a quality claim. See `docs/results/temperature_stability_local_4b_v0.1.5.json`.

## Pair set v1

`scripts/generate_synthetic_pairs.py --n-pairs 40 --seed 14` creates:

- **40 clean/defect pairs**,
- **80 calls**,
- all **5 defect types × 8**,
- all **14 scenarios** represented (2–3 pairs each).

### Full-call decision results (40 pairs, 80 tasks)

Both decision models scored the **full dialogue**, not a single turn. The judge prompt was not re-tuned for the full-call unit.

| Model | Mean clean | Mean defect | Mean delta | Pair detection |
|---|---:|---:|---:|---:|
| `gemini-decision-1` | 2.843 | 2.440 | **0.403** | **39/40** |
| `jev-1.14` | 3.025 | 2.555 | **0.470** | **37/40** |

Model-to-model mean absolute difference: **0.209** (max 0.535). Both models missed **0/40** pairs: 36 pairs were detected by both, 4 by only one. The errors are complementary, not shared.

Detection by defect type (mean clean−defect delta):

| Defect | Gemini | Jev | Reading |
|---|---:|---:|---|
| `premature_close` | 0.753 | 0.738 | most visible |
| `missing_empathy` | 0.515 | 0.742 | visible |
| `missing_verification` | 0.363 | 0.619 | visible |
| `overtalk` | 0.275 | 0.224 | weak |
| `wrong_policy` | 0.111 | 0.027 | **near-invisible**; Jev detects 5/8 |

**Unit-of-analysis effect:** the earlier 4-pair results use hand-built turn-level items with the defect in the final agent response and show deltas of 1.48–1.61. The 40-pair set uses full dialogues and the same rubric, and the delta falls to 0.40–0.47. Judge scores depend heavily on how much clean context surrounds the defect.

**Compliance implication:** an empathy rubric cannot police `wrong_policy`. This is exactly why `src/tr_callqa/rag/compliance.py` is rule-based and why empathy scores are not used as a compliance gate.

Artifact: `docs/results/pair_judge_decision_v0.1.3.json`. Rows are reproducible with `scripts/run_pair_judge.py` and `scripts/analyze_pair_judge.py`.

## Expanded sample (120 pairs, v0.1.7)

The decision-model and rule-layer experiment was repeated on **120 pairs / 240 calls** (seed 2026; 24 pairs per defect):

| Strategy | Detected | Rate | 95% CI |
|---|---:|---:|---:|
| Gemini | 115/120 | 95.8% | 90.6–98.2% |
| Jev | 111/120 | 92.5% | 86.4–96.0% |
| Mean | 114/120 | 95.0% | 89.5–97.7% |
| Mean + compliance | **120/120** | **100%** | 96.9–100% |

- Compliance alone: 50/120; 0/120 clean flags.
- Overlap: 6 only rule, 70 only judge, 44 both, 0 neither.
- The mean still does not beat the best single model; the rule layer closes the remaining verification/policy gap.
- The local 4B remains a 40-pair subset because 120-pair CPU inference is not practical on this host.

## Local judge full-call comparison (40 pairs)

The local Qwen3.5-4B Q4 judge scored all **40 pairs (80 tasks)** with the same single-slot configuration, so all three models are compared on exactly the same tasks:

| Model | Mean clean | Mean defect | Mean delta | Detection |
|---|---:|---:|---:|---:|
| local Qwen3.5-4B Q4 | 2.616 | 2.185 | **0.431** | **30/40** |
| Gemini Decision 1 | 2.843 | 2.440 | 0.403 | 39/40 |
| Jev 1.14 | 3.025 | 2.555 | 0.470 | **37/40** |

- Local vs Gemini: mean absolute difference **0.327**, Spearman **0.608**.
- Local vs Jev: mean absolute difference **0.436**, Spearman **0.623**.
- All three models missed **0/40** pairs; 29 were detected by all, 11 only by decision models.
- Local by defect: **8/8** `missing_empathy`, **7/8** `missing_verification`, **7/8** `premature_close`, **5/8** `overtalk`, **3/8** `wrong_policy`.
- The 20-pair subset gave 15/20 for the 4B, 19/20 for Gemini, 20/20 for Jev; the 40-pair run is the primary result.

The 4B has a larger mean delta than Gemini (0.431 vs 0.403) while detecting fewer pairs (30/40 vs 39/40), so mean delta alone is not a sufficient judge metric. It is a credible cheap first-pass empathy judge, not a verification or policy gate.

## Hybrid system (v0.1.6)

The three judges fail on different pairs, so a fixed hybrid was evaluated on the same 40 pairs:

| Strategy | Detected | Notes |
|---|---:|---|
| 3-model mean | **39/40** | covers all 3 Jev misses and 9/10 local misses; only `pair_0000` |
| Mean + rule compliance | **40/40** | 0/40 clean flags on this synthetic set |
| Majority vote (2/3) | 37/40 | weaker than the best single model |
| Consensus triage | 29 auto + 11 review | 0/40 all-miss |

Gemini + compliance and Jev + compliance also reach 40/40. The ensemble's value is vendor independence, not a higher count than the best single model. The compliance rules and defects come from the same synthetic generator; clean-only false positives and real calls are untested. See `docs/hybrid-judges.md` and `docs/results/hybrid_judges_v0.1.6.json`.

## Local judge result (4-pair turn-level)

Qwen3.5-4B Turkish SFT Q4 was run with llama.cpp in Docker (CPU). On four clean/defect pairs:

| Pair | Clean | Defect | Delta |
|---|---:|---:|---:|
| Billing | 2.65 | 1.50 | 1.15 |
| Outage | 2.85 | 1.35 | 1.50 |
| Cancellation | 2.50 | 2.15 | 0.35 |
| Device | 3.00 | 1.90 | 1.10 |

- Detection: **4/4**
- Mean delta: **1.025**
- Local-vs-decision mean absolute difference: **0.433**

The cancellation “no penalty” defect is under-detected by the 4B model. A local judge alone should not be used as a compliance gate.

## Decision-model result (4-pair turn-level)

Four clean/defect pairs (billing, outage, cancellation, device), two OpenCode Go decision models:

| Model | Mean clean | Mean defect | Mean delta |
|---|---:|---:|---:|
| `gemini-decision-1` | 2.979 | 1.500 | **1.479** |
| `jev-1.14` | 3.174 | 1.568 | **1.606** |

- Pairwise detection: **8/8** (4 pairs × 2 models)
- Model-to-model mean absolute difference: **0.155**
- Max difference: **0.361**

Artifacts:

- `docs/results/synthetic_e1_v0.1.2.json`
- `docs/results/synthetic_e1_v0.1.2_rows.jsonl`

## Reproduce

```bash
python scripts/analyze_synthetic_e1.py \
  --rows docs/results/synthetic_e1_v0.1.2_rows.jsonl \
  --out docs/results/synthetic_e1_v0.1.2.json
```

The rows can be regenerated with the decision-model path:

```bash
python scripts/run_pair_judge.py \
  --judge opencode --command opencode \
  --model gemini-decision-1 --limit 80 \
  --out results/pair_judge/gemini_80.json
```

If the OpenCode CLI is not on `PATH`, pass its full path to `--command`. Rows are written incrementally and `--resume` continues an interrupted run.

## Next

- Run repeated temperature-0.7 trials and a second paraphrase to estimate stability intervals.
- Run Pusula-9B or Bilge on GPU or a larger host; CPU is too slow for a sweep.
- Treat any human labels collected later as an external validation set, not a prerequisite.
