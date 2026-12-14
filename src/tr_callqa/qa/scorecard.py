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
    gate_min: float = 2.0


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
        not_applicable: dict[str, str] | None = None,
    ) -> None:
        missing = missing or {}
        not_applicable = not_applicable or {}
        scored = set(scores)
        absent = set(missing) | set(not_applicable)

        overlap = scored & absent
        if overlap:
            raise ValueError(f"criteria both scored and absent: {sorted(overlap)}")
        overlap_absent = set(missing) & set(not_applicable)
        if overlap_absent:
            raise ValueError(f"criteria both missing and not applicable: {sorted(overlap_absent)}")
        unscored = set(self.criterion_ids) - scored - absent
        if unscored:
            raise ValueError(f"missing criteria: {sorted(unscored)}")
        extra = scored - set(self.criterion_ids)
        if extra:
            raise ValueError(f"unknown criteria: {sorted(extra)}")
        for name, value in scores.items():
            if not 0.0 <= float(value) <= 4.0:
                raise ValueError(f"{name} must be in [0, 4], got {value}")
        for name, reason in missing.items():
            if not str(reason).strip():
                raise ValueError(f"{name} is missing but has no reason")
        for name, reason in not_applicable.items():
            if not str(reason).strip():
                raise ValueError(f"{name} is not applicable but has no reason")

    def coverage(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
        not_applicable: dict[str, str] | None = None,
    ) -> float:
        self.validate_scores(scores, missing, not_applicable)
        return round(
            sum(criterion.weight for criterion in self.criteria if criterion.id in scores),
            4,
        )

    def weighted_score(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
        not_applicable: dict[str, str] | None = None,
    ) -> float:
        self.validate_scores(scores, missing, not_applicable)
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
        not_applicable: dict[str, str] | None = None,
    ) -> list[str]:
        missing = missing or {}
        not_applicable = not_applicable or {}
        failures = []
        for criterion in self.criteria:
            if not criterion.critical:
                continue
            if criterion.id in not_applicable:
                continue
            if criterion.id in missing:
                failures.append(criterion.id)
                continue
            if float(scores[criterion.id]) < criterion.gate_min:
                failures.append(criterion.id)
        return failures

    def evaluate(
        self,
        scores: dict[str, float],
        missing: dict[str, str] | None = None,
        not_applicable: dict[str, str] | None = None,
    ) -> dict:
        overall = self.weighted_score(scores, missing, not_applicable)
        failures = self.critical_failures(scores, missing, not_applicable)
        return {
            "version": self.version,
            "overall": overall,
            "coverage": self.coverage(scores, missing, not_applicable),
            "critical_failures": failures,
            "not_applicable": sorted((not_applicable or {}).keys()),
            "review_required": bool(failures),
            "gate_passed": not failures,
            "display_label": "inceleme gerekli" if failures else self.score_label(overall),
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
        gate_min = float(raw.get("gate_min", payload.get("critical_threshold", 2.0)))
        if not 0.0 <= gate_min <= 4.0:
            raise ValueError(f"{raw['id']} gate_min must be in [0, 4]")
        criteria.append(
            QACriterion(
                id=raw["id"],
                name_tr=raw["name_tr"],
                weight=float(raw["weight"]),
                critical=bool(raw["critical"]),
                description=raw["description"],
                anchors=anchors,
                gate_min=gate_min,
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

    critical_threshold = float(payload.get("critical_threshold", 2.0))
    if not 0.0 <= critical_threshold <= 4.0:
        raise ValueError("critical_threshold must be in [0, 4]")

    return QARubric(
        version=payload["version"],
        language=payload["language"],
        criteria=tuple(criteria),
        critical_threshold=critical_threshold,
        instructions=tuple(payload.get("instructions", [])),
        global_notes=tuple(payload.get("global_notes", [])),
        labels=tuple(payload["scale"]["labels"]),
    )
