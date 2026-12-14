"""Turkish text normalization for ASR evaluation.

This is intentionally small and dependency-free. It does not try to replace a
full Turkish text normalizer; it removes the common mismatches that make WER
look worse than the recognizer actually is.
"""

from __future__ import annotations

import re

_ONES = (
    "sıfır",
    "bir",
    "iki",
    "üç",
    "dört",
    "beş",
    "altı",
    "yedi",
    "sekiz",
    "dokuz",
)
_TEENS = (
    "on",
    "yirmi",
    "otuz",
    "kırk",
    "elli",
    "altmış",
    "yetmiş",
    "seksen",
    "doksan",
)


def turkish_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i rules."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def number_to_turkish(value: int) -> str:
    """Spell an integer in Turkish for 0..999,999. Fallback: digits."""
    if value < 0:
        return "eksi " + number_to_turkish(-value)
    if value < 10:
        return _ONES[value]
    if value < 20:
        return "on" if value == 10 else "on " + _ONES[value - 10]
    if value < 100:
        tens, ones = divmod(value, 10)
        return _TEENS[tens - 1] + ("" if ones == 0 else " " + _ONES[ones])
    if value < 1_000:
        hundreds, rest = divmod(value, 100)
        prefix = "yüz" if hundreds == 1 else _ONES[hundreds] + " yüz"
        return prefix + ("" if rest == 0 else " " + number_to_turkish(rest))
    if value < 1_000_000:
        thousands, rest = divmod(value, 1_000)
        prefix = "bin" if thousands == 1 else number_to_turkish(thousands) + " bin"
        return prefix + ("" if rest == 0 else " " + number_to_turkish(rest))
    return str(value)


def normalize_text(text: str, expand_numbers: bool = True) -> str:
    """Normalize Turkish text for WER/CER comparison."""
    out = turkish_lower(text)
    out = out.replace("₺", " lira ").replace("%", " yüzde ")
    out = re.sub(r"\btl\b", " lira ", out)

    if expand_numbers:
        # Turkish thousands separator: 1.250 -> 1250; decimal comma: 12,5 -> 12.5
        out = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", out)
        out = out.replace(",", ".")
        out = re.sub(
            r"\d+",
            lambda match: number_to_turkish(int(match.group())),
            out,
        )

    out = "".join(char if char.isalnum() or char.isspace() else " " for char in out)
    return re.sub(r"\s+", " ", out).strip()
