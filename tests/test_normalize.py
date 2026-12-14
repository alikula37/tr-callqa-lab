from tr_callqa.asr.normalize import normalize_text, number_to_turkish, turkish_lower


def test_turkish_lower_handles_dotted_and_dotless_i() -> None:
    assert turkish_lower("İSTANBUL IŞIK") == "istanbul ışık"


def test_number_to_turkish() -> None:
    assert number_to_turkish(0) == "sıfır"
    assert number_to_turkish(7) == "yedi"
    assert number_to_turkish(10) == "on"
    assert number_to_turkish(21) == "yirmi bir"
    assert number_to_turkish(100) == "yüz"
    assert number_to_turkish(101) == "yüz bir"
    assert number_to_turkish(1000) == "bin"
    assert number_to_turkish(1250) == "bin iki yüz elli"


def test_normalize_text_expands_money_and_percent() -> None:
    out = normalize_text("Faturam 1.250 TL, %20 indirim!")
    assert "bin iki yüz elli lira" in out
    assert "yüzde yirmi" in out
    assert "," not in out
    assert "!" not in out


def test_normalize_text_is_idempotent() -> None:
    once = normalize_text("Merhaba, dünya! 12 ay taahhüt.")
    twice = normalize_text(once)
    assert once == twice
