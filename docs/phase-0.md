# Phase 0 — repository bootstrap

## What

A public, reproducible skeleton for the lab: packaging, CI, licensing, ethics, security, architecture notes, and a smoke test.

## Why

The project will mix code, data manifests, prompts, rubrics, and experiment results. Without a clear boundary between them, a public repo can accidentally publish real calls, PII, or a dataset whose license does not allow redistribution.

## Decisions

- Code: Apache-2.0.
- Raw audio/models: never committed.
- Data: download scripts only; revisions pinned.
- Three datasets excluded after license review.
- CI enforces lint, format, tests, lockfile, and build.

## Verification

```bash
uv lock --check
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv build
```

On Windows with Application Control blocking `.venv`:

```powershell
python -m pytest -q
python -m ruff check .
```

## Next

Phase 1 adds the dataset registry, download script, synthetic call generator, and policy tests.
