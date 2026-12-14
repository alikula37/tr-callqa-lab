"""Load and validate the versioned empathy rubric."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dimension:
    id: str
    name_tr: str
    weight: float
    description: str
    anchors: dict[int, str]


@dataclass(frozen=True)
class EmpathyRubric:
    version: str
    language: str
    dimensions: tuple[Dimension, ...]
    instructions: tuple[str, ...]
    global_notes: tuple[str, ...]
    labels: tuple[str, ...]

    @property
    def dimension_ids(self) -> tuple[str, ...]:
        return tuple(dimension.id for dimension in self.dimensions)

    def validate_scores(self, scores: dict[str, float]) -> None:
        missing = set(self.dimension_ids) - set(scores)
        extra = set(scores) - set(self.dimension_ids)
        if missing:
            raise ValueError(f"missing dimensions: {sorted(missing)}")
        if extra:
            raise ValueError(f"unknown dimensions: {sorted(extra)}")
        for name, value in scores.items():
            if not 0.0 <= float(value) <= 4.0:
                raise ValueError(f"{name} must be in [0, 4], got {value}")

    def weighted_score(self, scores: dict[str, float]) -> float:
        self.validate_scores(scores)
        total = sum(dimension.weight * float(scores[dimension.id]) for dimension in self.dimensions)
        return round(total, 4)

    def score_label(self, score: float) -> str:
        index = max(0, min(len(self.labels) - 1, int(round(score))))
        return self.labels[index]


def load_rubric(path: str | Path) -> EmpathyRubric:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    dimensions = []
    for raw in payload["dimensions"]:
        anchors = {int(key): value for key, value in raw["anchors"].items()}
        if sorted(anchors) != [0, 1, 2, 3, 4]:
            raise ValueError(f"{raw['id']} must define anchors 0..4")
        dimensions.append(
            Dimension(
                id=raw["id"],
                name_tr=raw["name_tr"],
                weight=float(raw["weight"]),
                description=raw["description"],
                anchors=anchors,
            )
        )

    ids = [dimension.id for dimension in dimensions]
    if len(ids) != len(set(ids)):
        raise ValueError("dimension ids must be unique")

    weight_sum = sum(dimension.weight for dimension in dimensions)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"weights must sum to 1.0, got {weight_sum}")

    scale = payload["scale"]
    return EmpathyRubric(
        version=payload["version"],
        language=payload["language"],
        dimensions=tuple(dimensions),
        instructions=tuple(payload.get("instructions", [])),
        global_notes=tuple(payload.get("global_notes", [])),
        labels=tuple(scale["labels"]),
    )
