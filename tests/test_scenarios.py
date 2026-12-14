from tr_callqa.data.scenarios import (
    DEFECTS,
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


def test_every_scenario_defect_changes_text() -> None:
    for key in SCENARIOS:
        _, clean, _ = generate_dialogue(key)
        clean_text = " ".join(turn.text for turn in clean)
        for defect in DEFECTS:
            _, changed, _ = generate_dialogue(key, defects=[defect])
            changed_text = " ".join(turn.text for turn in changed)
            assert changed_text != clean_text, (key, defect)
            assert changed, (key, defect)


def test_all_defects_combined_do_not_crash() -> None:
    for key in SCENARIOS:
        _, turns, _ = generate_dialogue(key, defects=list(DEFECTS))
        assert turns
        assert turns[-1].role == "agent"


def test_premature_close_ends_on_agent_closing() -> None:
    for key in SCENARIOS:
        _, turns, _ = generate_dialogue(key, defects=["premature_close"])
        assert turns[-1].role == "agent"
        assert "İyi günler" in turns[-1].text


def test_multi_defect_seeds_do_not_crash() -> None:
    for seed in range(200):
        defects = choose_defects(seed, clean_probability=0.0)
        for key in SCENARIOS:
            _, turns, _ = generate_dialogue(key, seed=seed, defects=defects)
            assert turns
