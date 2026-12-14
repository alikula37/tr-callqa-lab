from pathlib import Path

from tr_callqa.asr.mock import MockASR
from tr_callqa.asr.pipeline import reference_text, transcribe_call
from tr_callqa.audio.diarization import OracleDiarization


def test_mock_asr_uses_mapping() -> None:
    backend = MockASR(transcripts={"audio/a.wav": "merhaba"})
    result = backend.transcribe("audio/a.wav")
    assert result.text == "merhaba"
    assert result.segments[0].text == "merhaba"


def test_reference_text_and_transcribe_call(tmp_path) -> None:
    call = {
        "call_id": "c1",
        "audio_path": "audio/c1.wav",
        "turns": [
            {"role": "customer", "text": "Merhaba"},
            {"role": "agent", "text": "Buyurun"},
        ],
    }
    assert reference_text(call) == "Merhaba Buyurun"
    backend = MockASR(transcripts={"audio/c1.wav": "Merhaba Buyurun"})
    result = transcribe_call(call, backend, tmp_path)
    assert result.text == "Merhaba Buyurun"


def test_oracle_diarization() -> None:
    turns = [
        {"role": "customer", "start_s": 0.0, "end_s": 1.0},
        {"role": "agent", "start_s": 1.0, "end_s": 2.0},
    ]
    result = OracleDiarization(turns).diarize()
    assert result.num_speakers == 2
    assert [segment.speaker for segment in result.segments] == ["customer", "agent"]


def test_path_type_is_accepted() -> None:
    backend = MockASR(default_text="ok")
    result = backend.transcribe(Path("x.wav"))
    assert result.text == "ok"
