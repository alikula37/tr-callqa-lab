from tr_callqa.steering.compare import compare_conditions


def _row(task_id: str, condition: str, overall: float) -> dict:
    return {
        "task_id": task_id,
        "condition": condition,
        "overall": overall,
        "scores": {"validation": overall, "actionable_care": overall},
    }


def test_compare_conditions() -> None:
    rows = [
        _row("t1", "baseline", 2.0),
        _row("t1", "empathy", 3.0),
        _row("t2", "baseline", 2.5),
        _row("t2", "empathy", 2.5),
        _row("t3", "baseline", 3.0),
        _row("t3", "empathy", 2.0),
    ]
    metrics = compare_conditions(rows)
    assert metrics["conditions"]["baseline"]["n"] == 3
    assert metrics["conditions"]["empathy"]["mean_overall"] == 2.5
    assert metrics["paired"] == {
        "n": 3,
        "wins": 1,
        "ties": 1,
        "losses": 1,
        "win_rate": 0.3333,
        "mean_delta": 0.0,
    }
    assert metrics["conditions"]["empathy"]["mean_scores"]["validation"] == 2.5


def test_compare_handles_missing_pairs() -> None:
    metrics = compare_conditions([_row("t1", "baseline", 2.0)])
    assert metrics["paired"]["n"] == 0
    assert metrics["paired"]["win_rate"] is None
