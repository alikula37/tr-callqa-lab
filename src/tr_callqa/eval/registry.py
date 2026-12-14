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
  rubric_version TEXT,
  provider TEXT,
  model_digest TEXT,
  temperature REAL,
  seed INTEGER,
  git_commit TEXT,
  cost REAL,
  config_json TEXT
);

CREATE TABLE IF NOT EXISTS samples (
  run_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  task_id TEXT,
  call_id TEXT,
  condition_name TEXT,
  output_json TEXT,
  PRIMARY KEY (run_id, sample_id)
);

CREATE TABLE IF NOT EXISTS judge_scores (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  sample_id TEXT NOT NULL,
  judge_model TEXT,
  dimension TEXT NOT NULL,
  score REAL NOT NULL,
  confidence REAL,
  evidence TEXT,
  probabilities_json TEXT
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
    rubric_version: str = "",
    provider: str = "",
    model_digest: str = "",
    temperature: float | None = None,
    seed: int | None = None,
    git_commit: str = "",
    cost: float | None = None,
    config: dict | None = None,
) -> None:
    connection.execute(
        """
        INSERT INTO runs
        (run_id, created_at, dataset_hash, model_id, prompt_hash, rubric_version,
         provider, model_digest, temperature, seed, git_commit, cost, config_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
          dataset_hash=excluded.dataset_hash,
          model_id=excluded.model_id,
          prompt_hash=excluded.prompt_hash,
          rubric_version=excluded.rubric_version,
          provider=excluded.provider,
          model_digest=excluded.model_digest,
          temperature=excluded.temperature,
          seed=excluded.seed,
          git_commit=excluded.git_commit,
          cost=excluded.cost,
          config_json=excluded.config_json
        """,
        (
            run_id,
            datetime.now(UTC).isoformat(),
            dataset_hash,
            model_id,
            prompt_hash,
            rubric_version,
            provider,
            model_digest,
            temperature,
            seed,
            git_commit,
            cost,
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
        INSERT INTO samples
        (run_id, sample_id, task_id, call_id, condition_name, output_json)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id, sample_id) DO UPDATE SET
          task_id=excluded.task_id,
          call_id=excluded.call_id,
          condition_name=excluded.condition_name,
          output_json=excluded.output_json
        """,
        (
            run_id,
            sample_id,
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
    probabilities: dict | None = None,
) -> None:
    connection.execute(
        """
        INSERT INTO judge_scores
        (run_id, sample_id, judge_model, dimension, score, confidence, evidence,
         probabilities_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            sample_id,
            judge_model,
            dimension,
            float(score),
            confidence,
            evidence,
            json.dumps(probabilities or {}, ensure_ascii=False),
        ),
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
    scores = connection.execute(
        "SELECT COUNT(*) AS n FROM judge_scores WHERE run_id = ?", (run_id,)
    ).fetchone()
    return {
        "run": dict(row),
        "n_samples": int(samples["n"]),
        "n_judge_scores": int(scores["n"]),
        "metrics": [dict(metric) for metric in metrics],
    }
