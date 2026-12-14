"""Speaker diarization adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiarizationSegment:
    start_s: float
    end_s: float
    speaker: str


@dataclass
class DiarizationResult:
    segments: list[DiarizationSegment]
    num_speakers: int
    model: str


class OracleDiarization:
    """Use reference turn boundaries. Useful as a Phase 2 upper bound."""

    def __init__(self, turns: list[dict], model: str = "oracle") -> None:
        self.turns = turns
        self.model = model

    def diarize(self, audio_path: str | Path | None = None) -> DiarizationResult:
        segments = [
            DiarizationSegment(
                start_s=float(turn["start_s"]),
                end_s=float(turn["end_s"]),
                speaker=str(turn["role"]),
            )
            for turn in self.turns
        ]
        speakers = {segment.speaker for segment in segments}
        return DiarizationResult(
            segments=segments,
            num_speakers=len(speakers),
            model=self.model,
        )


class PyannoteDiarization:
    """Lazy pyannote.audio adapter.

    Requires `uv sync --extra diarization` and a Hugging Face token with
    access to the gated pipeline.
    """

    def __init__(
        self,
        model_id: str = "pyannote/speaker-diarization-community-1",
        token: str | None = None,
        num_speakers: int | None = 2,
    ) -> None:
        try:
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise ImportError("pyannote.audio is required: uv sync --extra diarization") from exc

        self.model_id = model_id
        self.num_speakers = num_speakers
        try:
            self.pipeline = Pipeline.from_pretrained(model_id, token=token)
        except TypeError:
            self.pipeline = Pipeline.from_pretrained(model_id, use_auth_token=token)

    def diarize(self, audio_path: str | Path) -> DiarizationResult:
        kwargs = {"num_speakers": self.num_speakers} if self.num_speakers else {}
        output = self.pipeline(str(audio_path), **kwargs)
        segments = [
            DiarizationSegment(
                start_s=float(turn.start),
                end_s=float(turn.end),
                speaker=str(speaker),
            )
            for turn, _, speaker in output.itertracks(yield_label=True)
        ]
        speakers = {segment.speaker for segment in segments}
        return DiarizationResult(
            segments=segments,
            num_speakers=len(speakers),
            model=self.model_id,
        )
