"""Tiny SQLite experiment registry."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  dataset_hash TEXT,
  model_id TEXT,
  prompt_hash TEXT,
  config_json TEXT
);

CREATE TABLE IF NOT EXISTS samples (
  sample_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  task_id TEXT,
  call_id TEXT,
  condition_name TEXT,
  output_json TEXT
);

CREATE TABLE IF NOT EXISTS judge_scores (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  judge_model TEXT,
  dimension TEXT NOT NULL,
  score REAL NOT NULL,
  confidence REAL,
  evidence TEXT
);

CREATE TABLE IF NOT EXISTS human_ratings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  sample_id TEXT NOT NULL,
  rater_id TEXT NOT NULL,
  dimension TEXT NOT NULL,
  score REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  metric TEXT NOT NULL,
  value REAL NOT NULL,
  ci_low REAL,
  ci_high REAL
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(out)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)
    connection.commit()


def create_run(
    connection: sqlite3.Connection,
    run_id: str,
    dataset_hash: str = "",
    model_id: str = "",
    prompt_hash: str = "",
    config: dict | None = None,
) -> None:
    connection.execute(
        """
        INSERT OR REPLACE INTO runs
        (run_id, created_at, dataset_hash, model_id, prompt_hash, config_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            datetime.now(UTC).isoformat(),
            dataset_hash,
            model_id,
            prompt_hash,
            json.dumps(config or {}, ensure_ascii=False),
        ),
    )
    connection.commit()


def add_sample(
    connection: sqlite3.Connection,
    sample_id: str,
    run_id: str,
    task_id: str = "",
    call_id: str = "",
    condition_name: str = "",
    output: dict | None = None,
) -> None:
    connection.execute(
        """
        INSERT OR REPLACE INTO samples
        (sample_id, run_id, task_id, call_id, condition_name, output_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            sample_id,
            run_id,
            task_id,
            call_id,
            condition_name,
            json.dumps(output or {}, ensure_ascii=False),
        ),
    )
    connection.commit()


def log_judge_score(
    connection: sqlite3.Connection,
    run_id: str,
    sample_id: str,
    dimension: str,
    score: float,
    judge_model: str = "",
    confidence: float | None = None,
    evidence: str = "",
) -> None:
    connection.execute(
        """
        INSERT INTO judge_scores
        (run_id, sample_id, judge_model, dimension, score, confidence, evidence)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (run_id, sample_id, judge_model, dimension, float(score), confidence, evidence),
    )
    connection.commit()


def log_human_rating(
    connection: sqlite3.Connection,
    sample_id: str,
    rater_id: str,
    dimension: str,
    score: float,
) -> None:
    connection.execute(
        """
        INSERT INTO human_ratings (sample_id, rater_id, dimension, score)
        VALUES (?, ?, ?, ?)
        """,
        (sample_id, rater_id, dimension, float(score)),
    )
    connection.commit()


def log_metric(
    connection: sqlite3.Connection,
    run_id: str,
    metric: str,
    value: float,
    ci_low: float | None = None,
    ci_high: float | None = None,
) -> None:
    connection.execute(
        """
        INSERT INTO metrics (run_id, metric, value, ci_low, ci_high)
        VALUES (?, ?, ?, ?, ?)
        """,
        (run_id, metric, float(value), ci_low, ci_high),
    )
    connection.commit()


def fetch_run(connection: sqlite3.Connection, run_id: str) -> dict | None:
    row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    metrics = connection.execute(
        "SELECT metric, value, ci_low, ci_high FROM metrics WHERE run_id = ?", (run_id,)
    ).fetchall()
    samples = connection.execute(
        "SELECT COUNT(*) AS n FROM samples WHERE run_id = ?", (run_id,)
    ).fetchone()
    return {
        "run": dict(row),
        "n_samples": int(samples["n"]),
        "metrics": [dict(metric) for metric in metrics],
    }
