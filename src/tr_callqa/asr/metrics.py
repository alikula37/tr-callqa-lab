"""WER, CER, and telecom-entity recall without external scoring libraries."""

from __future__ import annotations

import re
from collections import Counter

from tr_callqa.asr.normalize import normalize_text


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance with two rolling rows."""
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)

    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            cost = 0 if ref_item == hyp_item else 1
            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str, normalize: bool = True) -> float:
    ref = normalize_text(reference) if normalize else reference
    hyp = normalize_text(hypothesis) if normalize else hypothesis
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return edit_distance(ref_words, hyp_words) / len(ref_words)


def character_error_rate(reference: str, hypothesis: str, normalize: bool = True) -> float:
    ref = normalize_text(reference) if normalize else reference
    hyp = normalize_text(hypothesis) if normalize else hypothesis
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(list(ref), list(hyp)) / len(ref)


_ENTITY_PATTERNS = {
    "money": re.compile(r"\d+(?:[.,]\d+)?\s*(?:tl|lira|₺)", re.IGNORECASE),
    "percent": re.compile(r"%\s?\d+(?:[.,]\d+)?"),
    "date": re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b"),
    "duration": re.compile(
        r"\b\d+\s*(?:ay|gün|saat|dakika|dk|gb|mb)\b",
        re.IGNORECASE,
    ),
}


def extract_entities(text: str) -> list[str]:
    """Extract telecom-relevant entity strings in a normalized form."""
    found: list[str] = []
    for pattern in _ENTITY_PATTERNS.values():
        for match in pattern.finditer(text):
            value = normalize_text(match.group(0))
            found.append(value)
    return found


def entity_recall(reference: str, hypothesis: str) -> float:
    """Multiset recall of reference entities in the hypothesis."""
    ref = Counter(extract_entities(reference))
    hyp = Counter(extract_entities(hypothesis))
    if not ref:
        return 1.0
    matched = sum(min(count, hyp.get(entity, 0)) for entity, count in ref.items())
    return matched / sum(ref.values())


def entity_error_rate(reference: str, hypothesis: str) -> float:
    return 1.0 - entity_recall(reference, hypothesis)
