from tr_callqa.data.pairs import build_pairs, write_pairs_jsonl


def test_build_pairs() -> None:
    pairs = build_pairs(14, seed=14)
    assert len(pairs) == 14
    assert all(pair.clean_turns for pair in pairs)
    assert all(pair.defect_turns for pair in pairs)
    assert all(
        " ".join(turn.text for turn in pair.clean_turns)
        != " ".join(turn.text for turn in pair.defect_turns)
        for pair in pairs
    )
    assert len({pair.scenario for pair in pairs}) == 14


def test_write_pairs_jsonl(tmp_path) -> None:
    pairs = build_pairs(5, seed=1)
    path = write_pairs_jsonl(pairs, tmp_path / "pairs.jsonl")
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 10
