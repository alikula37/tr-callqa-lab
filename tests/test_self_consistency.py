from tr_callqa.eval.self_consistency import summarize_self_consistency

ROWS = [
    {"task_id": "t1", "repeat": 1, "overall": 3.0},
    {"task_id": "t1", "repeat": 2, "overall": 3.0},
    {"task_id": "t1", "repeat": 3, "overall": 3.0},
    {"task_id": "t2", "repeat": 1, "overall": 2.0},
    {"task_id": "t2", "repeat": 2, "overall": 1.0},
    {"task_id": "t2", "repeat": 3, "overall": 1.5},
]


def test_self_consistency_summary() -> None:
    summary = summarize_self_consistency(ROWS)
    assert summary["n_tasks"] == 2
    assert summary["n_repeats"] == 3
    assert summary["per_task"]["t1"]["all_equal"] is True
    assert summary["per_task"]["t2"]["all_equal"] is False
    assert summary["exact_repeat_rate"] == 0.5
    assert summary["mean_within_task_std"] > 0
    assert summary["caveat"]
