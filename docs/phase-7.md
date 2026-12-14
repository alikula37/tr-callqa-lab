# Phase 7 — API, dashboard, and MCP

## What

- `src/tr_callqa/api/app.py`: FastAPI endpoints for rubrics, empathy aggregation, QA gate, and compliance.
- `src/tr_callqa/dashboard/app.py`: Streamlit demo for compliance and scorecards.
- `src/tr_callqa/mcp_server.py`: MCP tools for OpenCode and other agents.
- `opencode.example.jsonc`: local MCP server configuration.

## API

```bash
uv run uvicorn tr_callqa.api.app:app --reload --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness |
| `GET /rubrics/empathy` | Empathy dimensions, weights, anchors |
| `GET /rubrics/qa` | QA criteria, weights, critical gates |
| `POST /empathy/aggregate` | Weighted empathy score from dimension scores |
| `POST /empathy/score` | Mock judge scoring (plumbing/demo) |
| `POST /qa/evaluate` | Weighted QA score + critical gate |
| `POST /compliance/check` | Rule-based compliance report |

## MCP

```bash
uv sync --extra mcp
uv run python -m tr_callqa.mcp_server
```

Tools exposed:

- `get_rubric(kind)`
- `aggregate_empathy(scores, missing)`
- `score_empathy(task)`
- `evaluate_qa(scores, missing, not_applicable)`
- `check_compliance(text, context)`

`opencode.example.jsonc` points OpenCode at the local stdio server:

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

The API and MCP server are intentionally local-only. Do not expose them without auth, TLS, and rate limiting.

## Dashboard

```bash
uv sync --extra app
uv run streamlit run src/tr_callqa/dashboard/app.py
```

Tabs:

- Compliance: paste an agent response and context, see flags and retrieval metadata.
- QA scorecard: sliders for eight criteria, overall score, coverage, critical gate.
- Empathy: sliders for eight dimensions, weighted score.

## Open items

- Replace the mock empathy endpoint with a real local/OpenCode judge adapter.
- Add call upload + ASR transcription to the dashboard.
- Add per-agent/team trend views from the SQLite registry.
- Add authentication and audit logging before any shared deployment.
- Add contract tests against a recorded OpenCode MCP session.
