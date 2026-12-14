"""faster-whisper adapter. The dependency is imported lazily."""

from __future__ import annotations

from pathlib import Path

from tr_callqa.asr.base import ASRResult, ASRSegment


class FasterWhisperASR:
    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "int8",
        language: str = "tr",
        beam_size: int = 5,
        cpu_threads: int = 0,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError("faster-whisper is required: uv sync --extra asr") from exc

        self.model_size = model_size
        self.language = language
        self.beam_size = beam_size
        model_kwargs = {"device": device, "compute_type": compute_type}
        if cpu_threads:
            model_kwargs["cpu_threads"] = cpu_threads
        self.model = WhisperModel(model_size, **model_kwargs)

    def transcribe(self, audio_path: str | Path) -> ASRResult:
        segments, info = self.model.transcribe(
            str(audio_path),
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=True,
        )
        rendered = [
            ASRSegment(
                start_s=float(segment.start),
                end_s=float(segment.end),
                text=segment.text.strip(),
            )
            for segment in segments
        ]
        text = " ".join(segment.text for segment in rendered).strip()
        return ASRResult(
            text=text,
            segments=rendered,
            language=info.language or self.language,
            model=f"faster-whisper:{self.model_size}",
            duration_s=float(getattr(info, "duration", 0.0) or 0.0),
        )
