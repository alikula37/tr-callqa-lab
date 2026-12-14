"""Small BM25 policy retriever with no external dependencies.

Turkish is agglutinative; a pure whitespace tokenizer misses `faturam` vs
`fatura`. This module applies light diacritic folding and suffix stripping so
the baseline is usable, not perfect.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from tr_callqa.asr.normalize import turkish_lower

_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")

_FOLD = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
    }
)

_STOPWORDS = {
    "acaba",
    "ama",
    "bir",
    "bu",
    "da",
    "de",
    "daha",
    "en",
    "gibi",
    "için",
    "ile",
    "mi",
    "mu",
    "mı",
    "mü",
    "ne",
    "o",
    "olan",
    "olarak",
    "ve",
    "veya",
    "ya",
}

_SUFFIXES = (
    "lar",
    "ler",
    "ları",
    "leri",
    "dan",
    "den",
    "tan",
    "ten",
    "dır",
    "dir",
    "dur",
    "dür",
    "ın",
    "in",
    "un",
    "ün",
    "sı",
    "si",
    "su",
    "sü",
    "ya",
    "ye",
    "da",
    "de",
    "ta",
    "te",
    "im",
    "ım",
    "m",
    "n",
)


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


def _stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(turkish_lower(text))
    return [
        _stem(token.translate(_FOLD))
        for token in tokens
        if token not in _STOPWORDS and len(token) > 1
    ]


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
    def __init__(
        self,
        chunks: list[PolicyChunk],
        k1: float = 1.5,
        b: float = 0.75,
        min_score: float = 0.0,
    ) -> None:
        if not chunks:
            raise ValueError("at least one policy chunk is required")
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.min_score = min_score
        self.version = chunks[0].version
        self.corpus_hash = hashlib.sha256(
            "\n".join(f"{chunk.policy_id}:{chunk.text}" for chunk in chunks).encode("utf-8")
        ).hexdigest()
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
        if top_k <= 0:
            return []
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
            if score > self.min_score:
                hits.append(RetrievalHit(chunk=chunk, score=round(score, 4)))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]


def load_retriever(path: str | Path) -> BM25Retriever:
    return BM25Retriever(load_policies(path))
