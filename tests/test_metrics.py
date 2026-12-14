from tr_callqa.asr.metrics import (
    character_error_rate,
    edit_distance,
    entity_error_rate,
    entity_recall,
    extract_entities,
    word_error_rate,
)


def test_edit_distance() -> None:
    assert edit_distance([], []) == 0
    assert edit_distance(["a"], []) == 1
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b"], ["a", "c"]) == 1


def test_wer_identical_is_zero() -> None:
    assert word_error_rate("Merhaba dünya", "Merhaba dünya") == 0.0


def test_wer_is_case_and_punctuation_insensitive() -> None:
    assert word_error_rate("Merhaba, dünya!", "merhaba dünya") == 0.0


def test_wer_one_substitution() -> None:
    assert word_error_rate("bir iki üç", "bir iki dört") == 1 / 3


def test_cer_one_character() -> None:
    assert character_error_rate("abc", "abd") == 1 / 3


def test_extract_entities() -> None:
    entities = extract_entities("1.250 TL ve %20 indirim, 12 ay taahhüt.")
    assert "bin iki yüz elli lira" in entities
    assert "yüzde yirmi" in entities
    assert "on iki ay" in entities


def test_entity_recall() -> None:
    reference = "1.250 TL ve %20 indirim"
    assert entity_recall(reference, reference) == 1.0
    assert entity_recall(reference, "indirim") == 0.0
    assert entity_error_rate(reference, "indirim") == 1.0
