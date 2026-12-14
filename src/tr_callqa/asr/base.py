"""ASR interfaces and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ASRSegment:
    start_s: float
    end_s: float
    text: str
    speaker: str | None = None


@dataclass
class ASRResult:
    text: str
    segments: list[ASRSegment] = field(default_factory=list)
    language: str = "tr"
    model: str = ""
    duration_s: float = 0.0


class ASRBackend(Protocol):
    def transcribe(self, audio_path: str | Path) -> ASRResult: ...
