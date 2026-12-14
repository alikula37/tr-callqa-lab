.PHONY: install lint test format api dashboard mcp

install:
	uv sync

lint:
	uv run ruff check .

test:
	uv run pytest -q

format:
	uv run ruff format .

api:
	uv run uvicorn tr_callqa.api.app:app --reload --port 8000

dashboard:
	uv run streamlit run src/tr_callqa/dashboard/app.py

mcp:
	uv run python -m tr_callqa.mcp_server
