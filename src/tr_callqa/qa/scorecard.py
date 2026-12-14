"""Load and evaluate the versioned QA scorecard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QACriterion:
    id: str
    name_tr: str
    weight: float
    critical: bool
    description: str
    anchors: dict[int, str]


@dataclass(frozen=True)
class QARubric:
    version: str
    language: str
    criteria: tuple[QACriterion, ...]
    critical_threshold: float
    instructions: tuple[str, ...]
    global_notes: tuple[str, ...]
    labels: tuple[str, ...]

    @property
    def criterion_ids(self) -> tuple[str, ...]:
        return tuple(criterion.id for criterion in self.criteria)

    def validate_scores(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
    ) -> None:
        missing = missing or {}
        overlap = set(scores) & set(missing)
        if overlap:
            raise ValueError(f"criteria both scored and missing: {sorted(overlap)}")
        unscored = set(self.criterion_ids) - set(scores) - set(missing)
        if unscored:
            raise ValueError(f"missing criteria: {sorted(unscored)}")
        extra = set(scores) - set(self.criterion_ids)
        if extra:
            raise ValueError(f"unknown criteria: {sorted(extra)}")
        for name, value in scores.items():
            if not 0.0 <= float(value) <= 4.0:
                raise ValueError(f"{name} must be in [0, 4], got {value}")
        for name, reason in missing.items():
            if not str(reason).strip():
                raise ValueError(f"{name} is missing but has no reason")

    def weighted_score(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
    ) -> float:
        self.validate_scores(scores, missing)
        available = [criterion for criterion in self.criteria if criterion.id in scores]
        weight_sum = sum(criterion.weight for criterion in available)
        if weight_sum == 0.0:
            raise ValueError("at least one criterion must be scored")
        total = sum(criterion.weight * float(scores[criterion.id]) for criterion in available)
        return round(total / weight_sum, 4)

    def critical_failures(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
    ) -> list[str]:
        missing = missing or {}
        failures = []
        for criterion in self.criteria:
            if not criterion.critical:
                continue
            if criterion.id in missing:
                failures.append(criterion.id)
                continue
            if float(scores[criterion.id]) < self.critical_threshold:
                failures.append(criterion.id)
        return failures

    def evaluate(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
    ) -> dict:
        overall = self.weighted_score(scores, missing)
        failures = self.critical_failures(scores, missing)
        return {
            "version": self.version,
            "overall": overall,
            "critical_failures": failures,
            "review_required": bool(failures),
            "gate_passed": not failures,
        }

    def score_label(self, score: float) -> str:
        index = max(0, min(len(self.labels) - 1, int(round(score))))
        return self.labels[index]


def load_qa_rubric(path: str | Path) -> QARubric:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    criteria = []
    for raw in payload["criteria"]:
        anchors = {int(key): value for key, value in raw["anchors"].items()}
        if sorted(anchors) != [0, 1, 2, 3, 4]:
            raise ValueError(f"{raw['id']} must define anchors 0..4")
        criteria.append(
            QACriterion(
                id=raw["id"],
                name_tr=raw["name_tr"],
                weight=float(raw["weight"]),
                critical=bool(raw["critical"]),
                description=raw["description"],
                anchors=anchors,
            )
        )

    ids = [criterion.id for criterion in criteria]
    if len(ids) != len(set(ids)):
        raise ValueError("criterion ids must be unique")
    weight_sum = sum(criterion.weight for criterion in criteria)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1.0, got {weight_sum}")
    if not criteria:
        raise ValueError("at least one criterion is required")
    if not any(criterion.critical for criterion in criteria):
        raise ValueError("at least one critical criterion is required")

    return QARubric(
        version=payload["version"],
        language=payload["language"],
        criteria=tuple(criteria),
        critical_threshold=float(payload.get("critical_threshold", 2.0)),
        instructions=tuple(payload.get("instructions", [])),
        global_notes=tuple(payload.get("global_notes", [])),
        labels=tuple(payload["scale"]["labels"]),
    )
