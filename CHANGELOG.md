# Changelog

## v0.1.8 — 2026-12-15

### Added

- Tracked raw synthetic pair datasets: `docs/results/synthetic_pairs_v1.jsonl` (80 rows) and `synthetic_pairs_v2.jsonl` (240 rows).
- Tracked raw expanded judge rows: `docs/results/expanded_decision_120pairs_v0.1.7_rows.jsonl` (480 rows).
- `docs/results/README.md` index, `docs/results/asr_samples_manifest.json`, and `tests/test_results_raw.py`.
- Dashboard **Kaynaklar** page with absolute GitHub links to the report, hybrid doc, judge source, raw data, and live JSON.
- README/report source map; raw ASR audio and model weights remain intentionally uncommitted.

### Fixed

- Clarified that GitHub Pages only serves `/docs`; `src/` and Markdown sources are on GitHub.
- Added raw data that was previously only in gitignored working directories.

## v0.1.7 — 2026-12-14

### Added

- Expanded main sample to **120 clean/defect pairs** (240 calls, seed 2026; 24 pairs per defect).
- Gemini detects **115/120** (95.8%, 95% CI 90.6–98.2), Jev **111/120** (92.5%, CI 86.4–96.0), the mean **114/120** (95.0%, CI 89.5–97.7).
- Rule-based compliance detects **50/120**; the union reaches **120/120** with **0/120** clean flags.
- Overlap: 6 pairs only rule, 70 only judge, 44 both, 0 neither.
- Dashboard **120 Çift** tab, 40-vs-120 comparison, confidence intervals, updated pitch/demo flow.
- `scripts/evaluate_expanded_experiment.py`, `docs/results/expanded_decision_120pairs_v0.1.7.json`, `docs/results/synthetic_pairs_v2_manifest.json`.

### Changed

- The mean ensemble still does not beat the best single model; its value is vendor independence and coverage of individual blind spots.
- Local 4B remains a 40-pair subset because 120-pair CPU inference is not practical on this host.
- Version bumped to **0.1.7**.

## v0.1.6 — 2026-12-14

### Added

- Hybrid judge evaluation: 3-model score mean detects **39/40**, covering all 3 Jev misses and 9/10 local misses; only `pair_0000` remains.
- Adding rule-based compliance reaches **40/40** on the synthetic pairs with **0/40** clean flags.
- Gemini + compliance and Jev + compliance also reach 40/40; the ensemble's value is vendor independence.
- Majority vote is worse (**37/40**); consensus triage is **29 auto + 11 human review + 0 all-miss**.
- `scripts/evaluate_hybrid_judges.py`, `docs/hybrid-judges.md`, `docs/results/hybrid_judges_v0.1.6.json`, and a **Hibrit** dashboard tab.

### Changed

- The dashboard now includes a plain-language purpose block, glossary, guided tour, and hybrid panel.
- Version bumped to **0.1.6**.

## v0.1.5 — 2026-12-14

### Added

- Local Qwen3.5-4B full-call sweep completed on all **40 pairs** (80 tasks): detection **30/40**, mean delta **0.431**.
- Same tasks: Gemini **39/40** (delta **0.403**), Jev **37/40** (delta **0.470**); local-vs-decision mean absolute difference **0.327 / 0.436**, Spearman **0.608 / 0.623**; **0/40** pairs missed by all three.
- Local 4B by defect: **8/8** `missing_empathy`, **7/8** `missing_verification`, **7/8** `premature_close`, **5/8** `overtalk`, **3/8** `wrong_policy`.
- Local 4B temperature sensitivity (0.7 vs 0.0) on 12 tasks / 5 complete pairs: mean absolute difference **0.250**, max **0.600**, Spearman **0.676**; **3/15** attempts failed (one missing dimension, two dropped connections; container OOM-killed).
- `docs/open-blockers.md` for human labels, licensed call-center ASR, and 9B hardware.

### Changed

- Local 4B mean delta (0.431) is higher than Gemini's (0.403) while detection is lower (30/40 vs 39/40). Mean delta alone is not a sufficient judge metric.
- The 20-pair comparison is retained as history; the 40-pair run is the primary local result.
- Version bumped to **0.1.5**.

## v0.1.4 — 2026-12-14

### Added

- Prompt-variant semantic-stability probes (`paraphrase`, `reverse_order`, `neutral_prefix`) and `scripts/analyze_prompt_stability.py`.
- On 5 pairs: mean absolute movement **0.021–0.050**, Spearman **0.939–1.000**; one marginal Gemini pair flips under neutral context.
- `faster-whisper large-v3-turbo` ASR baseline: wideband **WER 1.79% / CER 0.38%**; 8 kHz μ-law **WER 3.87% / CER 1.36%**.
- `--cpu-threads` for ASR inference and `--concurrency` for the pair judge.
- Local 4B 20-pair full-call comparison: **15/20**, delta **0.350**; Gemini **19/20**, Jev **20/20**; local-vs-decision Spearman **0.488**.
- `scripts/compare_pair_judges.py` for shared-task model comparison.

### Changed

- The 20-pair local run uses the original single-slot 4B configuration. A four-slot/concurrency experiment changed scores (pair_0000 clean 2.25 → 2.00) and was not used for the primary comparison.
- The 4B can have a larger mean delta than Gemini while detecting fewer pairs, so mean delta alone is not a sufficient judge metric.
- Version bumped to **0.1.4**.

## v0.1.3 — 2026-12-14

### Added

- Scenario set expanded from 6 to **14** (roaming, SIM loss, payment arrangement, fair usage, device warranty, e-invoice, complaint escalation, accessibility).
- **40 clean/defect synthetic pairs** → 80 full-dialogue calls, 5 defect types × 8.
- `scripts/run_pair_judge.py`, `scripts/analyze_pair_judge.py`, `src/tr_callqa/eval/pair_tasks.py`.
- Local **Qwen3.5-4B Turkish SFT Q4** judge running through `llama.cpp` in Docker; 4-pair turn-level detection **4/4**, delta **1.025**.
- Public ASR baseline: `faster-whisper small`, 8 read Turkish utterances, wideband **WER 7.95% / CER 1.32%**; 8 kHz μ-law **WER 11.76% / CER 2.73%**.
- Self-consistency run on 10 tasks × 3 repeats: Gemini exact repeat **1.0** / SD **0.0** / ICC **1.0**; Jev exact repeat **0.0** / SD **0.0122** / ICC **0.9964**.

### Changed

- Full-call decision judging on 40 pairs: Gemini **39/40**, delta **0.403**; Jev **37/40**, delta **0.470**.
- Local 4B full-call comparison on 10 pairs: **8/10**, delta **0.430**; Gemini **9/10**, Jev **10/10**; local-vs-decision Spearman **0.50–0.61**.
- Pusula-9B Q3 loaded and ran (single-pair smoke: clean 2.90 vs defect 3.00, no detection); needs ≥800 output tokens and is much slower than the 4B.
- Documented the unit-of-analysis effect: turn-level defects show much larger deltas than full-dialogue defects.
- `wrong_policy` is nearly invisible to empathy judges (0.111 / 0.027), confirming that compliance must stay rule-based.

## v0.1.2 — 2026-12-14

### Added

- Synthetic evaluation protocol for running without human labels.
- `src/tr_callqa/eval/synthetic.py` and `scripts/analyze_synthetic_e1.py`.
- Real synthetic E1 run: 4 clean/defect pairs, 2 OpenCode Go decision models, detection **8/8**, mean delta **1.479–1.606**, model disagreement **0.155**.
- Tracked raw rows and summary under `docs/results/`.

### Changed

- E1 is explicitly described as synthetic ground truth + model-to-model; human labels are optional external validation, not a prerequisite.

## v0.1.1 — 2026-12-14

### Added

- Real OpenCode Go decision-model sanity check on four synthetic tasks (model-to-model, not human).
- Labeling batch v1: 40 calls → 157 response tasks, 10 shared calibration tasks, rater A/B split.
- `scripts/create_labeling_batch.py` and `scripts/validate_annotations.py`.
- `docs/labeling-runbook.md` and tracked result manifests.

### Fixed

- Release audit gaps: extras for API/MCP, full `mcp.servers` config, reproduce block for compliance numbers, `valid_for_inference` gate, dataclass task builder, dry-run manifest write.
- Labeling batch counts and status documentation.

## v0.1.0 — 2026-12-14

### Added

- Reproducible synthetic Turkish call generation with telephone-channel simulation.
- Dataset manifest with pinned revisions and license review; risky sources excluded.
- Turkish ASR/diarization interfaces, Turkish normalization, WER/CER/entity recall.
- Empathy rubric v1 with annotation tasks, evidence/missing fields, QWK/ICC.
- Mock, local OpenAI-compatible, and OpenCode decisions judge adapters.
- Calibration, selective prediction, SQLite experiment registry, E1 runner.
- QA scorecard with per-criterion critical gates, coverage, and N/A handling.
- Synthetic telecom policy corpus, BM25 retrieval, role-aware compliance baseline.
- E2 prompt, E3 RAG, preference-pair builder, and activation-steering math.
- FastAPI service, Streamlit dashboard, and MCP server.
- Technical report, phase notes, ethics/security/licensing documents.

### Known limitations

- No real customer data; no human-labeled benchmark yet.
- Real ASR, real E1/E2/E3, DPO/LoRA, and activation runs are pending.
- The rubrics are drafts pending native Turkish QA review.
