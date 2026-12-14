.PHONY: install lint test format

install:
	uv sync

lint:
	uv run ruff check .

test:
	uv run pytest -q

format:
	uv run ruff format .
