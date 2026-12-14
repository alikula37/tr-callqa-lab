"""Small BM25 policy retriever with no external dependencies."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from tr_callqa.asr.normalize import turkish_lower

_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")


@dataclass(frozen=True)
class PolicyChunk:
    policy_id: str
    title: str
    text: str
    tags: tuple[str, ...]
    version: str

    def searchable_text(self) -> str:
        return f"{self.title} {' '.join(self.tags)} {self.text}"


@dataclass(frozen=True)
class RetrievalHit:
    chunk: PolicyChunk
    score: float


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(turkish_lower(text))


def load_policies(path: str | Path) -> list[PolicyChunk]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    version = str(payload.get("version", "unknown"))
    chunks = []
    for policy in payload["policies"]:
        chunks.append(
            PolicyChunk(
                policy_id=policy["id"],
                title=policy["title"],
                text=str(policy["text"]).strip(),
                tags=tuple(policy.get("tags", [])),
                version=version,
            )
        )
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[PolicyChunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("at least one policy chunk is required")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(chunk.searchable_text()) for chunk in chunks]
        self.doc_freqs = [Counter(tokens) for tokens in self.documents]
        self.doc_lengths = [len(tokens) for tokens in self.documents]
        self.avg_length = sum(self.doc_lengths) / len(self.doc_lengths)
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.documents:
            self.document_frequency.update(set(tokens))
        self.n_documents = len(self.documents)

    def _idf(self, term: str) -> float:
        df = self.document_frequency.get(term, 0)
        return math.log((self.n_documents - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        terms = tokenize(query)
        if not terms:
            return []
        hits = []
        for chunk, frequencies, length in zip(
            self.chunks, self.doc_freqs, self.doc_lengths, strict=True
        ):
            score = 0.0
            for term in terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / self.avg_length
                )
                score += self._idf(term) * frequency * (self.k1 + 1.0) / denominator
            if score > 0.0:
                hits.append(RetrievalHit(chunk=chunk, score=round(score, 4)))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]


def load_retriever(path: str | Path) -> BM25Retriever:
    return BM25Retriever(load_policies(path))
