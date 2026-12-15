# Phase 13 — v0.1.8 raw data and source access

## What changed

- Raw synthetic pairs and judge rows moved from gitignored working folders into tracked `docs/results/`:
  - `synthetic_pairs_v1.jsonl` (80 rows; 40 pairs, seed 14)
  - `synthetic_pairs_v2.jsonl` (240 rows; 120 pairs, seed 2026)
  - `expanded_decision_120pairs_v0.1.7_rows.jsonl` (480 rows; Gemini + Jev)
  - `asr_samples_manifest.json` (8 public read-speech references; audio not committed)
  - `docs/results/README.md` index
- Dashboard **Kaynaklar** page with absolute GitHub links to:
  - `docs/report.md`
  - `docs/hybrid-judges.md`
  - `src/tr_callqa/judge`
  - raw data and live JSON
- Explanation added: GitHub Pages serves only `/docs`; repository source under `src/` and Markdown docs live on GitHub.

## Still intentionally not committed

- Raw ASR audio and model weights (size/license); reproduction scripts documented.
- Temporary working directories `results/` and `data/processed/` remain gitignored.

## Verification

- All source and raw-data URLs return HTTP 200.
- Raw data tests check row counts (80 / 240 / 480) and the 8-sample ASR manifest.
- CI and Pages deployment are green.
