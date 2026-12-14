import json
import subprocess
import sys
from pathlib import Path

from tr_callqa.data.synthetic import GenerateConfig, generate_calls
from tr_callqa.empathy.annotation import build_response_tasks, write_tasks_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_e1_judge_validation.py"


def test_mock_e1_runner_writes_status_and_registry(tmp_path) -> None:
    calls = generate_calls(
        GenerateConfig(n_calls=2, seed=3, audio_mode="none"),
        tmp_path / "calls",
    )
    tasks = []
    for call in calls:
        tasks.extend(build_response_tasks(call.to_dict()))
    tasks_path = write_tasks_jsonl(tasks, tmp_path / "tasks.jsonl")

    out = tmp_path / "e1"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--tasks",
            str(tasks_path),
            "--judge",
            "mock",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "plumbing"
    assert metrics["valid_for_inference"] is False
    assert metrics["n_errors"] == 0
    assert (out / "registry.sqlite").exists()
    assert (out / "judge_scores.jsonl").exists()
    assert (out / "run_meta.json").exists()
