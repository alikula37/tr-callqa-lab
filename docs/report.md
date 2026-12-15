# tr-callqa-lab — technical report (v0.1.8)

## 1. Problem

Turkish call centers evaluate only a small sample of calls manually. A useful AI QA layer must do more than transcribe: it must score observable behaviors, cite evidence, respect policy, abstain when uncertain, and avoid turning a noisy score into an employment decision.

This repository is a **research and engineering scaffold** for that layer. It is not a validated production judge, and v0.1.8 makes no claim of real-world accuracy.

## 2. Scope

In scope:

- reproducible synthetic Turkish calls with known defects,
- Turkish ASR/diarization interfaces and WER/entity metrics,
- a versioned empathy rubric and annotation tooling,
- local/OpenCode judge adapters and calibration,
- a QA scorecard with critical gates,
- a synthetic policy corpus and compliance baseline,
- prompt/RAG/preference/activation steering scaffolding,
- a local API, dashboard, and MCP server.

Out of scope for v0.1.8:

- real customer calls or PII,
- a validated human-labeled benchmark,
- production HR decisions,
- telephony/CTI integration,
- a trained DPO/LoRA or activation-steered model.

## 3. Data

No raw audio or transcripts are committed. The manifest pins three sources:

| Source | Role | License note |
|---|---|---|
| `atasoglu/turkish-emotional-speech-11h` | synthetic speech/emotion fixture | Apache-2.0 |
| `emreseyhan/Turkish-customer-service-conversations` | text scenario seeds | CC BY 4.0 declared; provenance unverified |
| `RsGoksel/turkish-asr-benchmark-public` | ASR evaluation | mixed per subset |

Three sources are excluded after review: `issai/Turkish_Speech_Corpus` (YouTube-sourced), `veripazari/tr-full-dataset` (88-source re-license), and `Anilosan15/Synthetic_Turkish_TTS_Data` (TTS service terms/commercial ambiguity). See `DATA_LICENSES.md`.

## 4. Architecture

```text
synthetic calls → ASR/diarization → turn-aligned transcript
                                      │
                     ┌────────────────┼────────────────┐
                     ▼                ▼                ▼
              empathy rubric     QA scorecard    compliance RAG
                     │                │                │
                     └──────────► evidence + gate ◄─────┘
                                      │
                         calibration / abstention
                                      │
                         API / dashboard / MCP
```

OpenCode can act as the experiment orchestrator through MCP. The judge can be a local OpenAI-compatible model or OpenCode's `generate/decisions` endpoint.

## 5. Measurement layer

### Empathy rubric

Eight dimensions, 0–4 anchors, weights summing to 1.0:

- emotion recognition (0.10),
- validation (0.15),
- compassionate tone (0.15),
- actionable care (0.20),
- personalization (0.10),
- honesty and boundaries (0.15),
- repair (0.05),
- cultural appropriateness (0.10).

Missing/NA dimensions are representable. Evidence is per dimension in the annotation schema. Human agreement uses QWK and ICC; constant scores return `None` rather than false-perfect agreement.

### QA scorecard

Eight criteria; identity verification and compliance require ≥ 3, resolution requires ≥ 2. Missing evidence fails a critical gate; **not applicable** does not, but reduces coverage. `display_label` becomes “inceleme gerekli” when the gate fails.

### Compliance baseline

A transparent rule-based checker over a synthetic, generic telecom policy corpus. It is role-aware and order-aware: customer utterances do not count as verification, and disclosure before verification is flagged. Flags carry `retrieval_support`, policy version, corpus hash, and retriever config.

## 6. What has been measured

These are **synthetic baseline** results, not real-world performance.

| Check | Result |
|---|---|
| Unit/integration tests | 160+ passing |
| CI | lint, format, tests, lockfile, build |
| Clean-call false positives | **0/123** call level; **0/426** task level |
| Injected `missing_verification` recall | **20/21** calls |
| Injected `wrong_policy` recall | **15/16** calls |
| E1 judge validation | harness only for human comparison; mock status `plumbing` |
| Synthetic E1 (4 clean/defect pairs, 2 models) | turn-level detection **8/8**; mean delta **1.479** (Gemini) / **1.606** (Jev); model disagreement **0.155**; **model-to-model, not human** |
| Scenario set | 14 telecom/accessibility scenarios; 200-call compliance run |
| Main sample | **120 clean/defect pairs** → 240 full-dialogue calls; 24 pairs per defect |
| Main decision judges (120 pairs) | Gemini **115/120** (95.8%, CI 90.6–98.2), Jev **111/120** (92.5%, CI 86.4–96.0), mean **114/120** (95.0%, CI 89.5–97.7) |
| 40-pair subset | **40 clean/defect pairs** → 80 calls; 8 pairs per defect, used for local 4B and 3-model hybrid |
| Full-call decision judges (40-pair subset) | Gemini **39/40**, delta **0.403**; Jev **37/40**, delta **0.470**; disagreement **0.209**; `wrong_policy` near-invisible |
| Self-consistency (3 repeats) | Gemini exact repeat **1.0**, SD **0.0**, ICC **1.0**; Jev exact repeat **0.0**, SD **0.012**, ICC **0.996** |
| Prompt-variant stability (5 pairs) | mean abs diff **0.021–0.050**, Spearman **0.939–1.000**; detection stable except one Gemini pair |
| Local 4B temperature 0.7 vs 0.0 (5 pairs) | mean abs diff **0.250**, max **0.600**, Spearman **0.676**; **3/15** attempts failed |
| Local Qwen3.5-4B Q4 judge (4 pairs) | detection **4/4**, mean delta **1.025**, local-vs-decision mean abs diff **0.433**; cancellation defect under-detected |
| Local Qwen3.5-4B full-call (40 pairs) | detection **30/40**, delta **0.431**; misses 3/8 policy, 3/8 overtalk, 1/8 verification, 1/8 premature-close; Gemini 39/40, Jev 37/40 on the same tasks |
| Hybrid 3-model mean (40-pair subset) | detection **39/40**, delta **0.435**; covers all 3 Jev misses and 9/10 local misses; only `pair_0000` remains |
| Hybrid + rule compliance (40-pair subset) | **40/40** on synthetic pairs, **0/40** clean flags; majority vote is worse (37/40); consensus is 29 auto + 11 human review |
| Expanded decision set (120 pairs) | Gemini **115/120** (95.8%, CI 90.6–98.2), Jev **111/120** (92.5%, CI 86.4–96.0), mean **114/120** |
| Expanded + rule compliance | **120/120**, **0/120** clean flags; 6 only rule, 70 only judge, 44 both, 0 neither |
| Pusula-9B Q3 smoke (1 pair) | clean **2.90** vs defect **3.00**; no detection on `missing_verification`; 9B runs but is much slower |
| E2/E3 prompt/RAG | harness only; mock status `plumbing` |
| Real ASR WER | `faster-whisper small` / `large-v3-turbo` on 8 public read utterances: wideband **7.95% / 1.79%**; 8 kHz μ-law **11.76% / 3.87%** |
| Human empathy labels | batch created: 40 calls → 157 tasks, 10 shared calibration tasks; labels pending |
| DPO/LoRA/activation steering | math/scaffold only; no model training |

The compliance numbers come from the repository's own **injected defects**. They show that the baseline can recover the injector's signal; they are not evidence of performance on real calls.

A real OpenCode Go decision-model run is recorded in [`docs/results/synthetic_e1_v0.1.2.json`](results/synthetic_e1_v0.1.2.json): four clean/defect pairs, two decision models. Detection is **8/8**, mean clean−defect delta is **1.479** (Gemini Decision 1) and **1.606** (Jev 1.14), and model-to-model mean absolute disagreement is **0.155**. A three-repeat run on the same four tasks was exactly identical for Gemini (repeat rate 1.0, SD 0.0); Jev's 10-task run shows small jitter, documented below.

A local **Qwen3.5-4B Turkish SFT Q4** judge was also run (llama.cpp in Docker, CPU) on four turn-level pairs: detection **4/4**, mean clean−defect delta **1.025**, local-vs-decision mean absolute difference **0.433**. It under-detects the cancellation “no penalty” defect (delta 0.35), so a local judge alone is not a compliance gate. See [`docs/results/model_comparison_v0.1.3.json`](results/model_comparison_v0.1.3.json). This is still **synthetic ground truth**, not human validation; four pairs are far too few for an E1 claim.

The **40-pair** set scores whole dialogues rather than a single turn. With the same rubric, Gemini Decision 1 detects **39/40** pairs (mean delta **0.403**) and Jev 1.14 detects **37/40** (mean delta **0.470**); model disagreement is **0.209**. The delta is much smaller than the turn-level 4-pair result because clean context dilutes a local defect. By defect type, `premature_close` is most visible (≈0.75), `missing_empathy` and `missing_verification` are moderate, and `wrong_policy` is nearly invisible (0.111 for Gemini, 0.027 for Jev). Both models missed **0/40** pairs: 36 were detected by both and 4 by only one, so the errors are complementary. An empathy judge must not be used as a policy-compliance gate. See [`docs/results/pair_judge_decision_v0.1.3.json`](results/pair_judge_decision_v0.1.3.json).

On all 40 full-dialogue pairs, the local Qwen3.5-4B detects **30/40** (mean delta **0.431**), versus **39/40** for Gemini and **37/40** for Jev. Local-vs-Gemini mean absolute difference is **0.327** (Spearman **0.608**); local-vs-Jev is **0.436** (Spearman **0.623**). The local model catches all `missing_empathy` pairs but misses 1/8 verification, 3/8 overtalk, 1/8 premature-close, and 3/8 `wrong_policy` pairs; all three models missed **0/40** pairs. The 4B has a larger mean delta than Gemini while detecting fewer pairs, so mean delta alone is not sufficient. It is a credible cheap first pass, not a compliance gate. See [`docs/results/pair_judge_local_vs_decision_40pairs_v0.1.5.json`](results/pair_judge_local_vs_decision_40pairs_v0.1.5.json).

A **hybrid** was evaluated on the same 40 pairs. The mean of the three overall scores detects **39/40** (delta **0.435**), covering all 3 Jev misses and 9/10 local misses; only `pair_0000` remains. Adding the rule-based compliance layer closes that verification gap: **40/40** with **0/40** clean flags on this synthetic set. Gemini + compliance and Jev + compliance also reach 40/40; the ensemble's value is vendor independence, not a higher count than the best single model. Majority voting is worse (**37/40**); the useful workflow is consensus (**29 auto**) plus human review (**11 split**). See [`docs/hybrid-judges.md`](hybrid-judges.md).

The sample was then expanded to **120 pairs / 240 calls** (seed 2026; 24 pairs per defect). Gemini detects **115/120** (95.8%, 95% CI 90.6–98.2), Jev **111/120** (92.5%, CI 86.4–96.0), and their mean **114/120** (95.0%, CI 89.5–97.7). The mean still does not beat the best single model. Rule-based compliance alone detects **50/120**; the union reaches **120/120** with **0/120** clean flags. In the overlap, 6 pairs are caught only by the rule, 70 only by the judges, 44 by both, and 0 by neither. The larger sample confirms the pattern and narrows the confidence intervals. The local 4B remains a 40-pair subset because CPU inference on 120 pairs is not practical on this host. See [`docs/results/expanded_decision_120pairs_v0.1.7.json`](results/expanded_decision_120pairs_v0.1.7.json).

Pusula-9B Q3 was also loaded with llama.cpp (`--jinja`, 4k context) and ran. On one `missing_verification` pair it scored clean **2.90** vs defect **3.00**, so it did not detect the defect; this is a one-pair smoke test, not a ranking. It needs ≥800 output tokens (400 truncates the JSON) and is several times slower than the 4B on CPU. See [`docs/local-judge.md`](local-judge.md).

On **10 full-dialogue tasks × 3 repeats**, Gemini is exactly repeatable (exact rate **1.0**, within-task SD **0.0**, ICC **1.0**). Jev is not exactly repeatable (exact rate **0.0**) but its within-task SD is only **0.0122** and ICC is **0.9964**; exact repeat rate is therefore too strict a criterion for continuous scores. These are repeat-consistency results, not semantic stability; prompt paraphrases and temperature variation are separate tests.

**Prompt-variant stability** was tested on ten tasks (five pairs) with a reworded prompt plus reversed dimension order and with an irrelevant neutral prefix. Mean absolute score movement is **0.021–0.050**, Spearman rank correlation is **0.939–1.000**, and detection is stable except for one marginal Gemini pair that flips from miss to detection under the neutral prefix. This is a small, one-repeat probe, not a full semantic-stability guarantee. See [`docs/results/prompt_stability_decision_models_v0.1.3.json`](results/prompt_stability_decision_models_v0.1.3.json).

**Temperature sensitivity** is much larger. The local 4B at temperature **0.7** versus **0.0** on 12 shared tasks (five complete pairs) shows mean absolute difference **0.250**, max **0.600**, exact match **0.167**, and Spearman **0.676**. Three of 15 attempts failed (one missing dimension, two dropped connections when the container exited 137). Temperature 0.0 is the reproducible setting. See [`docs/results/temperature_stability_local_4b_v0.1.5.json`](results/temperature_stability_local_4b_v0.1.5.json).

### Reproduce the compliance numbers

```bash
python scripts/generate_calls.py --n 200 --seed 14 --out /tmp/calls
python scripts/export_annotation_tasks.py --calls /tmp/calls/calls.jsonl --out /tmp/tasks.jsonl
python scripts/check_compliance.py --input /tmp/calls/calls.jsonl --kind calls
python scripts/check_compliance.py --input /tmp/tasks.jsonl --kind tasks
```

The same summary is tracked in [`docs/results/compliance_v0.1.3.json`](results/compliance_v0.1.3.json). The older six-scenario result is kept as [`compliance_v0.1.0.json`](results/compliance_v0.1.0.json) for history; it is not reproducible at HEAD.

## 7. Reproducibility

- Dataset revisions are pinned in `data/manifests/sources.yaml`.
- Synthetic calls write `run.json` with config, package version, git commit, manifest hash.
- E1 writes dataset/prompt hashes, per-task errors, a SQLite registry, and explicit `status`/`valid_for_inference`.
- Raw data, generated audio, and working results are gitignored; the tracked synthetic pairs, raw judge rows, and summaries are indexed in `docs/results/README.md`.
- CI runs `uv lock --check`, `uv sync --locked`, lint, format, tests, and build.

## 8. Limitations

- Synthetic dialogues are templates, not natural Turkish conversation.
- Tone audio is not speech and cannot validate ASR.
- The empathy rubric is a draft; native Turkish review, EFA/CFA, and weight sensitivity are pending.
- The QA weights are face-valid, not empirically derived.
- Rule-based compliance has limited coverage and morphology brittleness.
- BM25 is a lexical baseline; Turkish suffix handling is heuristic.
- The OpenCode `generate/decisions` path is an experimental API. The v0.1.3–v0.1.8 runs use it through the local OpenCode CLI against the background server; results are recorded, but the API may change.
- No human labels means no real E1/E2/E3 effect can be reported. See `docs/open-blockers.md` for the human-label, licensed-ASR, and 9B hardware blockers.

## 9. Roadmap

1. Native Turkish review of both rubrics; label the 157-task batch; ICC/QWK gate.
2. Real ASR baseline on licensed Turkish speech; entity WER.
3. Real E1 with local and OpenCode judges; calibration and bias audit.
4. Gold query→policy set; retrieval recall@k; claim-level LLM compliance judge.
5. Frozen E2/E3 split with cluster bootstrap; human primary endpoint.
6. DPO/LoRA on preference pairs; compliance non-inferiority.
7. Activation steering with a norm-matched random-direction control.
8. Production concerns: auth, audit logs, retention, KVKK/GDPR review.

## 10. Ethics

The system is decision support for coaching and QA triage, not automated employment action. Scores require evidence; uncertain cases abstain; protected attributes are never inferred from voice; real data stays outside the repository. See `ETHICS.md`.

## 11. v0.1.7 addendum

The main sample was expanded to **120 pairs / 240 calls** (seed 2026; 24 pairs per defect). Gemini detects **115/120** (95.8%, 95% CI 90.6–98.2), Jev **111/120** (92.5%, CI 86.4–96.0), and their mean **114/120** (95.0%, CI 89.5–97.7). The mean does not beat the best single model. Rule-based compliance detects **50/120**; the union is **120/120** with **0/120** clean flags. Six pairs are caught only by the rule, 70 only by the judges, 44 by both, and 0 by neither. The local 4B remains a 40-pair subset because 120-pair CPU inference is not practical on this host. The interview dashboard has a dedicated **120 Çift** tab and an updated 60-second pitch.

## 12. v0.1.6 addendum

A **hybrid** was evaluated on the same 40 pairs. The mean of the three overall scores detects **39/40** (delta **0.435**) and covers all 3 Jev misses and 9/10 local misses; only `pair_0000` remains. Adding the rule-based compliance layer closes that verification gap: **40/40** with **0/40** clean flags on this synthetic set. Gemini + compliance and Jev + compliance also reach 40/40; the ensemble's value is vendor independence, not a higher count than the best single model. Majority voting is worse (**37/40**); the useful workflow is consensus (**29 auto**) plus human review (**11 split**). The compliance rules and defects share the same synthetic generator, so this is a controlled signal test, not real-call performance. See `docs/hybrid-judges.md`.

## 13. v0.1.5 addendum

The local **Qwen3.5-4B** sweep now covers all **40 pairs** (80 tasks): detection **30/40**, mean delta **0.431**. On the same tasks Gemini detects **39/40** (delta **0.403**) and Jev **37/40** (delta **0.470**). Local-vs-Gemini mean absolute difference is **0.327** (Spearman **0.608**); local-vs-Jev is **0.436** (Spearman **0.623**). All three models missed **0/40** pairs; 29 were detected by all, 11 only by decision models. The 4B detects **8/8** `missing_empathy`, **7/8** `missing_verification`, **7/8** `premature_close`, **5/8** `overtalk`, and **3/8** `wrong_policy`. Its mean delta is larger than Gemini's while its detection rate is lower, so mean delta alone is not sufficient.

Temperature **0.7** versus **0.0** for the local 4B on 12 tasks (five complete pairs) gives mean absolute difference **0.250**, max **0.600**, exact match **0.167**, and Spearman **0.676**. Three of 15 attempts failed: one response omitted a dimension and two connections dropped when the container exited 137 (OOM-killed). Temperature 0.0 remains the reproducible setting.

## 14. v0.1.4 addendum

Prompt-variant stability was tested on ten tasks (five pairs) with a reworded prompt plus reversed dimension order and with an irrelevant neutral prefix. Mean absolute score movement is **0.021–0.050**, Spearman rank correlation is **0.939–1.000**, and detection is stable except for one marginal Gemini pair that flips from miss to detection under the neutral prefix.

The local **Qwen3.5-4B** full-call comparison was extended to **20 pairs**: detection **15/20** (mean delta **0.350**), versus **19/20** for Gemini and **20/20** for Jev. Local-vs-Gemini mean absolute difference is **0.372** (Spearman **0.488**); local-vs-Jev is **0.480** (Spearman **0.488**). The 4B catches all `missing_empathy` pairs but misses 1/4 verification, 1/4 overtalk, 1/4 premature-close, and 2/4 policy pairs. All three models missed **0/20** pairs. The 4B can have a larger mean delta than Gemini while detecting fewer pairs, so mean delta alone is not sufficient.

The ASR baseline now includes **`faster-whisper large-v3-turbo`**: wideband **WER 1.79% / CER 0.38%**; after the 8 kHz μ-law round-trip, **WER 3.87% / CER 1.36%**. This is still read speech, not call-center telephony. All result summaries remain `valid_for_inference: false`.

## 15. v0.1.3 addendum

The synthetic set grew to **14 scenarios and 40 clean/defect pairs** (80 full-dialogue calls), with all five defect types represented eight times. On full-dialogue scoring, Gemini Decision 1 detects **39/40** pairs (mean delta **0.403**) and Jev 1.14 detects **37/40** (mean delta **0.470**). No pair was missed by both models: 36 were detected by both and 4 by only one. `wrong_policy` is nearly invisible to an empathy judge (delta 0.111 / 0.027), so compliance remains rule-based.

The local **Qwen3.5-4B Turkish SFT Q4** judge detects **8/10** pairs on the shared full-dialogue subset (delta **0.430**), versus 9/10 for Gemini and 10/10 for Jev; local-vs-decision Spearman is **0.500–0.608**. It catches all empathy, overtalk, and premature-close pairs but misses one verification and one policy pair. **Pusula-9B Q3** loads and runs, but a one-pair smoke did not detect its `missing_verification` defect and exceeds ~20 minutes per task on this host. On 10 tasks × 3 repeats, Gemini is exactly repeatable (ICC **1.0**); Jev is not exact (exact rate **0.0**) but has SD **0.0122** and ICC **0.9964**.

The public ASR baseline uses `faster-whisper small` on eight read Turkish utterances: wideband **WER 7.95% / CER 1.32%**; after an 8 kHz μ-law round-trip, **WER 11.76% / CER 2.73%**. This is not call-center telephony. All synthetic judge artifacts remain `valid_for_inference: false`.

## 16. v0.1.2 addendum

Without human labels, the evaluation is a **synthetic ground-truth protocol**: injected defects and clean/defect pairs. The v0.1.2 run uses four pairs (billing, outage, cancellation, device) and two OpenCode Go decision models. Detection is 8/8, mean clean−defect delta is 1.479 / 1.606, and model-to-model mean absolute disagreement is 0.155. This is not human validation; it is a sanity check that the judge responds to the intended manipulation. See `docs/synthetic-eval-protocol.md`.

## 17. v0.1.1 addendum

- Release audit fixes: documented extras for API/MCP, full `mcp.servers` config, reproduce block for the compliance numbers, `valid_for_inference=false` until human reliability passes, dataclass task builder, and dry-run no longer writes a manifest.
- Real OpenCode Go decision-model run: `gemini-decision-1` vs `jev-1.14` on four clean/defect pairs. Detection 8/8, mean clean−defect delta 1.479 / 1.606, model disagreement 0.155. This is **synthetic ground truth and model-to-model**, not human validation.
- Labeling batch v1: 40 synthetic calls → 157 response tasks, 10 shared calibration tasks, 73/74 rater split. Labels are pending; see `docs/labeling-runbook.md`.
