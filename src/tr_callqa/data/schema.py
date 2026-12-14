"""Small, serializable data model for synthetic calls."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Role = Literal["agent", "customer"]


@dataclass(frozen=True)
class Turn:
    role: Role
    text: str
    start_s: float = 0.0
    end_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Call:
    call_id: str
    scenario: str
    domain: str
    language: str
    turns: list[Turn]
    defects: list[str] = field(default_factory=list)
    audio_path: str | None = None
    sample_rate: int = 8000
    duration_s: float = 0.0
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
