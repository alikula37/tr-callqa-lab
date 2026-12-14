# tr-callqa-lab

Turkish call center QA & empathy evaluation lab.

This repository is a personal research and engineering project. It is **not affiliated with, endorsed by, or using data from any employer or client**. All experiments use synthetic or publicly licensed data. Do not put real customer calls, PII, or confidential business data in this repository.

## What this is

A reproducible lab for measuring and steering the quality of Turkish call center conversations:

- synthetic Turkish call generation with telephone-channel simulation,
- ASR + diarization baselines with Turkish normalization,
- an empathy rubric with human annotation,
- LLM judges with calibrated scores and abstention,
- a QA scorecard with evidence-grounded compliance checks,
- prompt / RAG / fine-tuning / activation-steering experiments,
- a small API, dashboard, and MCP server for experimentation.

## What this is not

- Not a production HR decision system.
- Not a replacement for human QA reviewers.
- Not a source of real customer data.
- Not a claim that a single empathy score is universally valid.

## Status

| Phase | Topic | Status |
|---|---|---|
| 0 | Repository bootstrap | in progress |
| 1 | Data manifest + synthetic calls | planned |
| 2 | ASR + diarization baseline | planned |
| 3 | Empathy rubric + human labels | planned |
| 4 | Judge validation (E1) | planned |
| 5 | QA scorecard + compliance RAG | planned |
| 6 | Steering experiments (E2–E5) | planned |
| 7 | API + dashboard + MCP | planned |
| 8 | Release + report | planned |

## Quickstart

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

Optional extras:

```bash
uv sync --extra audio --extra asr --extra mcp
```

## Repository layout

```text
src/tr_callqa/        Python package
  audio/              VAD, channel simulation, audio utilities
  asr/                ASR adapters and Turkish normalization
  empathy/            Empathy rubric and measurement battery
  judge/              Local LLM and OpenCode judge adapters
  rag/                Policy retrieval and compliance checks
  eval/               Metrics, calibration, experiment registry
  api/                FastAPI service
  mcp_server.py       MCP server for OpenCode
configs/              Experiment configs
data/                 Data manifests and download scripts (no raw audio in git)
experiments/          Per-experiment code and reports
rubrics/              Versioned JSON rubrics
results/              Small metrics artifacts (no audio/models)
tests/                Unit and smoke tests
docs/                 Architecture and phase notes
```

## Data

Raw audio and model weights are not committed. See [`DATA_LICENSES.md`](DATA_LICENSES.md) and [`data/README.md`](data/README.md). Download scripts pin dataset revisions and write checksums.

## Ethics

See [`ETHICS.md`](ETHICS.md). The system is designed for **human-in-the-loop coaching and QA triage**, not automated employment decisions.

## License

Code: Apache-2.0. Original rubrics and synthetic artifacts: CC BY 4.0 unless stated otherwise. Third-party datasets keep their own licenses.
