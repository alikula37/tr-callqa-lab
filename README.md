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
| 0 | Repository bootstrap | done |
| 1 | Data manifest + synthetic calls | done |
| 2 | ASR + diarization baseline | in progress (real model run pending) |
| 3 | Empathy rubric + human labels | in progress (rubric + tooling) |
| 4 | Judge validation (E1) | in progress (hardened tooling; real E1 pending) |
| 5 | QA scorecard + compliance RAG | in progress (hardened baseline) |
| 6 | Steering experiments (E2–E5) | in progress (harness + math) |
| 7 | API + dashboard + MCP | in progress (local demo) |
| 8 | Release + report | planned |

Phase notes live in [`docs/`](docs/). Start with [`docs/phase-0.md`](docs/phase-0.md), then [`docs/phase-1.md`](docs/phase-1.md), [`docs/phase-2.md`](docs/phase-2.md), [`docs/phase-3.md`](docs/phase-3.md), [`docs/phase-4.md`](docs/phase-4.md), [`docs/phase-5.md`](docs/phase-5.md), [`docs/phase-6.md`](docs/phase-6.md), and [`docs/phase-7.md`](docs/phase-7.md). The rater instructions are in [`docs/annotation-guide.md`](docs/annotation-guide.md).

## Quickstart

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

On Windows, if Application Control blocks the repo-local `.venv`, run the tests with the system Python instead:

```powershell
python -m pytest -q
python -m ruff check .
```

Optional extras:

```bash
uv sync --extra data --extra audio --extra asr --extra mcp
```

## Repository layout

Current (Phase 0–1):

```text
src/tr_callqa/        Python package
  audio/              WAV I/O, TTS adapters, channel simulation, VAD, diarization
  asr/                ASR adapters, Turkish normalization, WER/CER/entity metrics
  data/               Scenario templates and synthetic call generation
  empathy/            Rubric loading, annotation tasks, QWK/ICC metrics
  judge/              Mock, local LLM, and OpenCode decisions adapters
  eval/               Calibration, selective prediction, SQLite registry
  qa/                 QA rubric, critical gates, weighted score
  rag/                BM25 policy retrieval and rule-based compliance
  steering/           Prompt/RAG generators, preferences, activation math
  api/                FastAPI endpoints
  dashboard/          Streamlit demo
  mcp_server.py       MCP tools for OpenCode
scripts/              Download and generation entry points
configs/              Experiment configs (planned)
data/manifests/       Dataset registry and license metadata
data/                 Downloaded data is gitignored
experiments/          Per-experiment code and reports
rubrics/              Versioned JSON rubrics (empathy v1 included)
results/              Small metrics artifacts
tests/                Unit, policy, and manifest tests
docs/                 Architecture and phase notes
```

Planned (Phase 8): release report and reproducibility pass.

## Data

Raw audio and model weights are not committed. See [`DATA_LICENSES.md`](DATA_LICENSES.md) and [`data/manifests/sources.yaml`](data/manifests/sources.yaml).

Download scripts pin dataset revisions and record provenance metadata. Checksums and a full dataset registry schema land in Phase 2. The current default sources are deliberately narrow:

- `atasoglu/turkish-emotional-speech-11h` — Apache-2.0, synthetic.
- `emreseyhan/Turkish-customer-service-conversations` — text only, license declared but provenance unverified.
- `RsGoksel/turkish-asr-benchmark-public` — ASR evaluation, mixed per-subset licenses.

Three sources are explicitly excluded after a license review: `issai/Turkish_Speech_Corpus`, `veripazari/tr-full-dataset`, and `Anilosan15/Synthetic_Turkish_TTS_Data`. The reasons are recorded in `DATA_LICENSES.md` and `data/manifests/sources.yaml`.

## Local MCP (Phase 7)

[`opencode.example.jsonc`](opencode.example.jsonc) is a target configuration for the MCP server. The `tr_callqa.mcp_server` module does not exist yet; do not enable it until Phase 7.

## Ethics

See [`ETHICS.md`](ETHICS.md). The system is designed for **human-in-the-loop coaching and QA triage**, not automated employment decisions.

## License

Code: Apache-2.0. Original rubrics and synthetic artifacts: CC BY 4.0 unless stated otherwise; see [`NOTICE`](NOTICE). Third-party datasets keep their own licenses.
