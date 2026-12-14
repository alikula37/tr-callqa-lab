# Changelog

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
