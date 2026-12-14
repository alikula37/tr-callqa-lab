"""Deterministic ASR mock for tests and pipeline plumbing."""

from __future__ import annotations

from pathlib import Path

from tr_callqa.asr.base import ASRResult, ASRSegment


class MockASR:
    def __init__(
        self,
        transcripts: dict[str, str] | None = None,
        default_text: str = "mock transcript",
        model: str = "mock",
    ) -> None:
        self.transcripts = transcripts or {}
        self.default_text = default_text
        self.model = model

    def transcribe(self, audio_path: str | Path) -> ASRResult:
        key = str(audio_path)
        text = self.transcripts.get(key)
        if text is None:
            name = Path(audio_path).name
            text = next(
                (
                    candidate
                    for path, candidate in self.transcripts.items()
                    if Path(path).name == name
                ),
                self.default_text,
            )
        segment = ASRSegment(start_s=0.0, end_s=0.0, text=text)
        return ASRResult(text=text, segments=[segment], model=self.model)
