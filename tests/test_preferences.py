from tr_callqa.steering.preferences import build_pairs, load_pairs_jsonl, write_pairs_jsonl


def _row(task_id: str, condition: str, overall: float, text: str) -> dict:
    return {
        "task_id": task_id,
        "condition": condition,
        "overall": overall,
        "text": text,
        "prompt": f"prompt-{task_id}",
    }


def test_build_pairs_only_above_margin() -> None:
    rows = [
        _row("t1", "baseline", 2.0, "zayıf"),
        _row("t1", "empathy", 3.0, "iyi"),
        _row("t2", "baseline", 2.5, "orta"),
        _row("t2", "empathy", 2.7, "biraz daha iyi"),
    ]
    pairs = build_pairs(rows, min_margin=0.5)
    assert len(pairs) == 1
    assert pairs[0].task_id == "t1"
    assert pairs[0].chosen == "iyi"
    assert pairs[0].rejected == "zayıf"


def test_pairs_roundtrip(tmp_path) -> None:
    rows = [
        _row("t1", "baseline", 2.0, "zayıf"),
        _row("t1", "empathy", 3.0, "iyi"),
    ]
    pairs = build_pairs(rows)
    path = write_pairs_jsonl(pairs, tmp_path / "pairs.jsonl")
    loaded = load_pairs_jsonl(path)
    assert loaded[0]["prompt"] == "prompt-t1"
    assert loaded[0]["margin"] == 1.0
