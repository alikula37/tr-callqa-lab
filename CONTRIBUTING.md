# Contributing

This is a personal project, but the workflow is intentionally reproducible.

## Setup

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

## Workflow

1. Pick a phase issue.
2. Create a branch: `phase-<n>-<short-name>`.
3. Keep changes small and testable.
4. Add or update tests.
5. Update the relevant phase note in `docs/`.
6. Open a PR using the template.
7. Merge only when CI is green.

## Commit style

Use conventional commits:

- `chore: bootstrap repository`
- `feat(data): add synthetic call generator`
- `feat(asr): add Turkish ASR baseline`
- `test(empathy): add rubric validation`
- `docs: add phase-1 report`

Phase notes use `docs/phase-<n>.md`. Keep them short: what changed, why, verification, next.

## Data rules

- Never commit raw audio, real transcripts, PII, secrets, or model weights.
- Put download scripts in `scripts/` and manifests in `data/manifests/`.
- Record the dataset revision and license in `DATA_LICENSES.md`.
