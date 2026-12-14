import json
import subprocess
import sys
from pathlib import Path

from tr_callqa.data.synthetic import GenerateConfig, generate_calls
from tr_callqa.empathy.annotation import build_response_tasks, write_tasks_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_e2_prompt_steering.py"


def test_e2_mock_runner(tmp_path) -> None:
    calls = generate_calls(
        GenerateConfig(n_calls=1, seed=3, audio_mode="none"),
        tmp_path / "calls",
    )
    tasks = []
    for call in calls:
        tasks.extend(build_response_tasks(call.to_dict()))
    tasks_path = write_tasks_jsonl(tasks, tmp_path / "tasks.jsonl")

    out = tmp_path / "e2"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--tasks",
            str(tasks_path),
            "--judge",
            "mock",
            "--generator",
            "mock",
            "--limit",
            "2",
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
    assert metrics["n_tasks"] == 2
    assert metrics["paired"]["n"] == 2
    assert len((out / "responses.jsonl").read_text(encoding="utf-8").splitlines()) == 4
