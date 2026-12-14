# Phase 8 — v0.1.3 release

## Release contents

- Repository bootstrap, policy/CI, data manifest, synthetic calls.
- Turkish ASR/diarization interfaces, WER/CER/entity metrics.
- Empathy rubric v1, annotation tooling, QWK/ICC.
- Judge adapters (mock/local/OpenCode), calibration, SQLite registry, E1 runner.
- QA scorecard with per-criterion critical gates.
- Synthetic policy corpus, BM25 retrieval, role-aware compliance baseline.
- E2/E3 harness, preference-pair builder, activation-steering math.
- FastAPI service, Streamlit dashboard, MCP server.
- Technical report and phase notes.
- v0.1.3: 14 scenarios, 40 clean/defect pairs, full-call decision and local 4B comparisons, 10×3 self-consistency, Pusula-9B smoke, wideband/8 kHz ASR baseline.

## Verification

```bash
uv lock --check
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv build
```

## Release checklist

- [x] CI green on `main`
- [x] No raw audio, PII, secrets, or company names
- [x] Data licenses documented; risky sources excluded
- [x] Technical report written
- [x] API/dashboard/MCP documented
- [x] `v0.1.3` release prepared
- [ ] Native Turkish rubric review
- [ ] Human-labeled E1
- [x] Public ASR baseline (8 read utterances; licensed call-center ASR pending)
- [ ] Model-specific DPO/activation runs

## What v0.1.3 is not

It is not a validated judge, a production service, or evidence of real-world accuracy. It is a reproducible scaffold with explicit limitations.
