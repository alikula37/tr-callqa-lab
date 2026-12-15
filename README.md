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
- prompt / RAG / preference / activation-steering experiments,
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
| 2 | ASR + diarization baseline | partial: 8-clip public ASR done (small WER 7.95%; large-v3-turbo 1.79%); diarization pending |
| 3 | Empathy rubric + human labels | in progress (rubric + tooling) |
| 4 | Judge validation (E1) | in progress (hardened tooling; real E1 pending) |
| 5 | QA scorecard + compliance RAG | in progress (hardened baseline) |
| 6 | Steering experiments (E2–E5) | in progress (harness + math) |
| 7 | API + dashboard + MCP | done (local demo) |
| 8 | Release + report | done (v0.1.3) |
| 9 | v0.1.4 extensions | done (v0.1.4) |
| 10 | v0.1.5 extensions | done (v0.1.5) |
| 11 | v0.1.6 hybrid + dashboard | done (v0.1.6) |
| 12 | v0.1.7 expanded 120-pair sample | done (v0.1.7) |
| 13 | v0.1.8 raw data + source access | done (v0.1.8) |

Phase notes live in [`docs/`](docs/). The technical report is [`docs/report.md`](docs/report.md). Start with [`docs/phase-0.md`](docs/phase-0.md) and follow the phases. Open blockers (human labels, licensed ASR, 9B hardware) are tracked in [`docs/open-blockers.md`](docs/open-blockers.md). Rater instructions are in [`docs/annotation-guide.md`](docs/annotation-guide.md).

## Quickstart

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

On Windows, if Application Control blocks the repo-local `.venv`:

```powershell
python -m pytest -q
python -m ruff check .
```

Optional extras:

```bash
uv sync --extra data --extra audio --extra asr --extra diarization --extra mcp --extra app
```

## Try it

The API, dashboard, and MCP server need extras. From a fresh clone:

```bash
uv sync --extra app --extra mcp --extra diarization
```

```bash
# API
uv run uvicorn tr_callqa.api.app:app --reload --port 8000

# Dashboard
uv run streamlit run src/tr_callqa/dashboard/app.py

# MCP server (for OpenCode)
uv run python -m tr_callqa.mcp_server

# E2/E3 harness with mock plumbing
python scripts/generate_calls.py --n 4 --out /tmp/calls
python scripts/export_annotation_tasks.py --calls /tmp/calls/calls.jsonl --out /tmp/tasks.jsonl
python scripts/run_e2_prompt_steering.py --tasks /tmp/tasks.jsonl --judge mock --generator mock --limit 6
python scripts/run_e3_rag_steering.py --tasks /tmp/tasks.jsonl --judge mock --generator mock --limit 6

# Human labeling batch (40 calls, 157 response tasks, 10 shared calibration tasks)
python scripts/create_labeling_batch.py --n-calls 40 --seed 14 --shared 10
```

## Interview dashboard

A self-contained, offline HTML dashboard is tracked at [`docs/interview-dashboard.html`](docs/interview-dashboard.html). Open it directly in a browser; no server or extra dependencies are needed. It includes a **120 Çift** main-sample tab, model selectors, a pair explorer, a hybrid-judge panel, stability/ASR/compliance panels, a presentation mode, and a 60-second interview pitch.

Live: https://alikula37.github.io/tr-callqa-lab/

```bash
python scripts/build_interview_dashboard.py
```

## Results so far

These are **synthetic baseline** numbers, not real-world performance:

| Check | Result |
|---|---|
| Tests | 180+ passing; CI green |
| Public ASR baseline | 8 read utterances: `small` wideband **WER 7.95%**; `large-v3-turbo` wideband **1.79%**, 8 kHz μ-law **3.87%** |
| Main sample | **120 clean/defect pairs** → 240 calls; 24 pairs per defect |
| Main decision judges (120 pairs) | Gemini **115/120** (95.8%), Jev **111/120** (92.5%), mean **114/120** (95.0%) |
| 40-pair subset | **40 clean/defect pairs** → 80 calls; 8 pairs per defect, used for local 4B and 3-model hybrid |
| Full-call decision judges (40-pair subset) | Gemini **39/40**, delta **0.403**; Jev **37/40**, delta **0.470**; both-wrong **0/40**; `wrong_policy` near-invisible |
| Human labeling batch | 40 calls → 157 tasks; 10 shared calibration tasks; labels pending |
| Clean-call false positives | **0/123** call level; **0/426** task level |
| Injected `missing_verification` recall | **20/21** calls |
| Injected `wrong_policy` recall | **15/16** calls |
| Synthetic E1 (4 pairs, 2 models) | clean-vs-defect detection **8/8**, mean delta **1.48–1.61**, model disagreement **0.155**; turn-level, not human validation |
| Self-consistency (10 tasks × 3 repeats) | Gemini exact repeat **1.0**, SD **0.0**, ICC **1.0**; Jev exact repeat **0.0**, SD **0.012**, ICC **0.996** |
| Prompt-variant stability (5 pairs) | mean abs diff **0.021–0.050**, Spearman **0.939–1.000**; one Gemini pair flips |
| Local Qwen3.5-4B Q4 judge | 4-pair turn-level **4/4**, delta **1.025**; 40-pair full-call **30/40**, delta **0.431**, including 3/8 `wrong_policy` misses |
| Pusula-9B Q3 smoke | 1 pair: clean **2.90** vs defect **3.00**; no detection; 9B runs but is much slower |
| Local 4B temperature 0.7 vs 0.0 (5 pairs) | mean abs diff **0.250**, max **0.600**, Spearman **0.676**; **3/15** attempts failed |
| Hybrid judges (3-model mean, 40 pairs) | **39/40**, delta **0.435**; covers all 3 Jev misses and 9/10 local misses; only `pair_0000` remains |
| Hybrid + rule compliance (40 pairs) | **40/40** on the synthetic pairs, **0/40** clean flags; Gemini+compliance also 40/40 |
| Expanded decision set (120 pairs) | Gemini **115/120** (95.8%, CI 90.6–98.2); Jev **111/120** (92.5%, CI 86.4–96.0); mean **114/120** |
| Expanded + rule compliance | **120/120**, **0/120** clean flags; 6 pairs only rule, 70 only judge, 44 both, 0 neither |

The compliance numbers come from injected defects; they show the baseline recovers the injector's signal, not that it works on real calls. See [`docs/report.md`](docs/report.md) for limitations. Hybrid details and caveats are in [`docs/hybrid-judges.md`](docs/hybrid-judges.md).

## Repository layout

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
scripts/              Download, generation, evaluation, and experiment entry points
data/manifests/       Dataset registry and license metadata
data/policies/        Synthetic telecom policy corpus
data/exemplars/       Synthetic empathy exemplars
rubrics/              Versioned JSON rubrics
results/              Generated metrics (gitignored)
tests/                Unit, policy, manifest, API, and integration tests
docs/                 Architecture, phase notes, and technical report
```

## Data

Raw audio and model weights are not committed. Tracked synthetic pairs, raw judge rows, and result summaries are indexed in [`docs/results/README.md`](docs/results/README.md). See [`DATA_LICENSES.md`](DATA_LICENSES.md) and [`data/manifests/sources.yaml`](data/manifests/sources.yaml).

Download scripts pin dataset revisions and record provenance metadata. File-level checksums are a follow-up. The default sources are deliberately narrow:

- `atasoglu/turkish-emotional-speech-11h` — Apache-2.0, synthetic.
- `emreseyhan/Turkish-customer-service-conversations` — text only, license declared but provenance unverified.
- `RsGoksel/turkish-asr-benchmark-public` — ASR evaluation, mixed per-subset licenses.

Three sources are explicitly excluded after review: `issai/Turkish_Speech_Corpus`, `veripazari/tr-full-dataset`, and `Anilosan15/Synthetic_Turkish_TTS_Data`. Reasons are in `DATA_LICENSES.md`.

## Local MCP

[`opencode.example.jsonc`](opencode.example.jsonc) configures OpenCode to launch the local MCP server. The server object must sit under `mcp.servers`:

```jsonc
{
  "mcp": {
    "servers": {
      "callqa": {
        "type": "local",
        "command": ["uv", "run", "python", "-m", "tr_callqa.mcp_server"],
        "cwd": "."
      }
    }
  }
}
```

Tools: `get_rubric`, `aggregate_empathy`, `score_empathy`, `evaluate_qa`, `check_compliance`.

## Ethics

See [`ETHICS.md`](ETHICS.md). The system is designed for **human-in-the-loop coaching and QA triage**, not automated employment decisions.

## License

Code: Apache-2.0. Original rubrics and synthetic artifacts: CC BY 4.0 unless stated otherwise; see [`NOTICE`](NOTICE). Third-party datasets keep their own licenses.
