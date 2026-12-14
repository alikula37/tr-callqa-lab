"""Retrieve synthetic empathy exemplars for E3."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from tr_callqa.rag.retriever import tokenize


@dataclass(frozen=True)
class EmpathyExemplar:
    id: str
    customer: str
    response: str
    tags: tuple[str, ...]

    def searchable_text(self) -> str:
        return f"{self.customer} {self.response} {' '.join(self.tags)}"


def load_exemplars(path: str | Path) -> list[EmpathyExemplar]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        EmpathyExemplar(
            id=item["id"],
            customer=item["customer"],
            response=str(item["response"]).strip(),
            tags=tuple(item.get("tags", [])),
        )
        for item in payload["examples"]
    ]


class ExemplarRetriever:
    def __init__(self, exemplars: list[EmpathyExemplar]) -> None:
        if not exemplars:
            raise ValueError("at least one exemplar is required")
        self.exemplars = exemplars
        self.documents = [tokenize(item.searchable_text()) for item in exemplars]
        self.frequencies = [Counter(tokens) for tokens in self.documents]
        self.lengths = [len(tokens) for tokens in self.documents]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        self.df: Counter[str] = Counter()
        for tokens in self.documents:
            self.df.update(set(tokens))

    def _idf(self, term: str) -> float:
        n = len(self.documents)
        df = self.df.get(term, 0)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 2) -> list[EmpathyExemplar]:
        terms = tokenize(query)
        if not terms or top_k <= 0:
            return []
        scored = []
        for exemplar, frequencies, length in zip(
            self.exemplars, self.frequencies, self.lengths, strict=True
        ):
            score = 0.0
            for term in terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + 1.5 * (0.25 + 0.75 * length / self.avg_length)
                score += self._idf(term) * frequency * 2.5 / denominator
            if score > 0:
                scored.append((score, exemplar))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [exemplar for _, exemplar in scored[:top_k]]


def as_prompt_examples(exemplars: list[EmpathyExemplar]) -> list[dict]:
    return [
        {"customer": exemplar.customer, "response": exemplar.response} for exemplar in exemplars
    ]
