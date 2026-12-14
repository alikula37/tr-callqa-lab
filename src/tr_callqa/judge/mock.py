"""Deterministic mock judge for tests and pipeline plumbing."""

from __future__ import annotations

import hashlib

from tr_callqa.empathy.rubric import EmpathyRubric
from tr_callqa.judge.base import JudgeResult, JudgeScore


class MockJudge:
    def __init__(self, default_score: float = 2.5, model: str = "mock-judge") -> None:
        self.default_score = default_score
        self.model = model

    @property
    def name(self) -> str:
        return self.model

    def _score_for(self, task_id: str, dimension: str) -> float:
        digest = hashlib.sha256(f"{task_id}:{dimension}".encode()).digest()
        offset = (digest[0] % 3) - 1  # -1, 0, +1
        return max(0.0, min(4.0, self.default_score + offset))

    def score(self, task: dict, rubric: EmpathyRubric) -> JudgeResult:
        scores = {
            dimension.id: JudgeScore(
                dimension=dimension.id,
                score=self._score_for(task["task_id"], dimension.id),
                confidence=0.7,
                evidence="mock",
            )
            for dimension in rubric.dimensions
        }
        overall = rubric.weighted_score({name: value.score for name, value in scores.items()})
        return JudgeResult(
            task_id=task["task_id"],
            judge=self.model,
            scores=scores,
            overall=overall,
        )
