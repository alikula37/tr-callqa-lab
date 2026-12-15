import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"


def _rows(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (RESULTS / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_tracked_synthetic_pairs_are_present() -> None:
    assert len(_rows("synthetic_pairs_v1.jsonl")) == 80
    assert len(_rows("synthetic_pairs_v2.jsonl")) == 240
    assert len(_rows("expanded_decision_120pairs_v0.1.7_rows.jsonl")) == 480
    asr = json.loads((RESULTS / "asr_samples_manifest.json").read_text(encoding="utf-8"))
    assert asr["n"] == 8


def test_tracked_expanded_rows_cover_both_models() -> None:
    rows = _rows("expanded_decision_120pairs_v0.1.7_rows.jsonl")
    models = {row["model"] for row in rows}
    assert len(models) == 2
    assert all("overall" in row and "scores" in row for row in rows)
