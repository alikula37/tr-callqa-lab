"""Judge interfaces and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from tr_callqa.empathy.rubric import EmpathyRubric


@dataclass(frozen=True)
class JudgeScore:
    dimension: str
    score: float
    confidence: float = 1.0
    probabilities: dict[int, float] = field(default_factory=dict)
    evidence: str = ""


@dataclass
class JudgeResult:
    task_id: str
    judge: str
    scores: dict[str, JudgeScore]
    overall: float | None = None
    raw: dict | None = None

    def score_dict(self) -> dict[str, float]:
        return {name: value.score for name, value in self.scores.items()}

    def mean_confidence(self) -> float:
        if not self.scores:
            return 0.0
        return sum(score.confidence for score in self.scores.values()) / len(self.scores)


class JudgeBackend(Protocol):
    def score(self, task: dict, rubric: EmpathyRubric) -> JudgeResult: ...
