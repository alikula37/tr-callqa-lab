"""Call-level ASR plumbing."""

from __future__ import annotations

from pathlib import Path

from tr_callqa.asr.base import ASRBackend, ASRResult


def reference_text(call: dict) -> str:
    return " ".join(turn["text"] for turn in call.get("turns", [])).strip()


def transcribe_call(
    call: dict,
    backend: ASRBackend,
    root: str | Path,
) -> ASRResult:
    audio_path = call.get("audio_path")
    if not audio_path:
        raise ValueError(f"call {call.get('call_id')} has no audio_path")
    return backend.transcribe(Path(root) / audio_path)
