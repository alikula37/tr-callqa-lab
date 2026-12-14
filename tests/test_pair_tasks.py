from tr_callqa.eval.pair_tasks import build_tasks, format_transcript


def test_format_transcript() -> None:
    turns = [
        {"role": "customer", "text": "Merhaba"},
        {"role": "agent", "text": "Buyurun"},
    ]
    assert format_transcript(turns) == "MÜŞTERİ: Merhaba\nAJAN: Buyurun"


def test_build_tasks_does_not_put_defect_in_transcript() -> None:
    rows = [
        {
            "pair_id": "pair_0000",
            "condition": "defect",
            "scenario": "billing_dispute",
            "domain": "billing",
            "defect": "missing_verification",
            "turns": [
                {"role": "customer", "text": "Faturam yüksek"},
                {"role": "agent", "text": "Hemen bakıyorum"},
            ],
        }
    ]
    tasks = build_tasks(rows)
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == "pair_0000_defect"
    assert "missing_verification" not in tasks[0]["transcript"]
    assert tasks[0]["defect"] == "missing_verification"
