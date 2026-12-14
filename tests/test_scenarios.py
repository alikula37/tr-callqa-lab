from tr_callqa.data.scenarios import (
    SCENARIOS,
    apply_defects,
    choose_defects,
    generate_dialogue,
)


def test_has_six_telecom_scenarios() -> None:
    assert len(SCENARIOS) >= 6
    assert len({scenario.domain for scenario in SCENARIOS.values()}) >= 4


def test_dialogues_alternate_roles() -> None:
    for key in SCENARIOS:
        _, turns, _ = generate_dialogue(key)
        roles = [turn.role for turn in turns]
        assert roles[0] == "customer"
        assert all(left != right for left, right in zip(roles, roles[1:], strict=False))


def test_missing_empathy_removes_markers() -> None:
    _, turns, _ = generate_dialogue("billing_dispute", defects=["missing_empathy"])
    agent_text = " ".join(turn.text for turn in turns if turn.role == "agent").lower()
    assert "haklısınız" not in agent_text
    assert "sizi anlıyorum" not in agent_text


def test_wrong_policy_adds_a_claim() -> None:
    _, turns, _ = generate_dialogue("billing_dispute", defects=["wrong_policy"])
    agent_text = " ".join(turn.text for turn in turns if turn.role == "agent").lower()
    assert "ceza" in agent_text


def test_premature_close_truncates() -> None:
    _, clean, _ = generate_dialogue("internet_outage")
    _, short, _ = generate_dialogue("internet_outage", defects=["premature_close"])
    assert len(short) < len(clean)


def test_choose_defects_is_deterministic() -> None:
    assert choose_defects(123) == choose_defects(123)


def test_apply_defects_keeps_turn_schema() -> None:
    _, turns, _ = generate_dialogue("tariff_change")
    changed = apply_defects(turns, ["missing_verification"], seed=1)
    assert len(changed) == len(turns)
    assert all(turn.text for turn in changed)
