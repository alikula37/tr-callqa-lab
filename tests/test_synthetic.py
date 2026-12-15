import json

import numpy as np
import pytest

from tr_callqa.audio.wav import read_pcm16
from tr_callqa.data.synthetic import (
    GenerateConfig,
    generate_calls,
    load_calls_jsonl,
    write_calls_jsonl,
)


def test_generate_calls_without_audio(tmp_path) -> None:
    calls = generate_calls(
        GenerateConfig(n_calls=3, seed=11, audio_mode="none"),
        tmp_path,
    )
    assert len(calls) == 3
    assert (tmp_path / "calls.jsonl").exists()
    assert all(call.audio_path is None for call in calls)
    assert all(call.language == "tr" for call in calls)
    assert all(call.turns for call in calls)


def test_generate_calls_with_tone_audio(tmp_path) -> None:
    calls = generate_calls(
        GenerateConfig(n_calls=2, seed=5, audio_mode="tone"),
        tmp_path,
    )
    assert len(calls) == 2
    for call in calls:
        assert call.audio_path is not None
        audio_path = tmp_path / call.audio_path
        assert audio_path.exists()
        samples, sample_rate = read_pcm16(audio_path)
        assert sample_rate == 8_000
        assert samples.size > 0
        assert np.isfinite(samples).all()
        assert call.duration_s > 0
        starts = [turn.start_s for turn in call.turns]
        assert starts == sorted(starts)


def test_jsonl_roundtrip(tmp_path) -> None:
    calls = generate_calls(
        GenerateConfig(n_calls=1, seed=1, audio_mode="none"),
        tmp_path,
    )
    path = write_calls_jsonl(calls, tmp_path / "roundtrip.jsonl")
    rows = load_calls_jsonl(path)
    assert len(rows) == 1
    assert rows[0]["call_id"] == calls[0].call_id
    assert json.loads(json.dumps(rows[0], ensure_ascii=False))["language"] == "tr"


def test_clips_mode_requires_backend(tmp_path) -> None:
    try:
        generate_calls(GenerateConfig(n_calls=1, audio_mode="clips"), tmp_path)
    except ValueError as exc:
        assert "tts_backend" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_invalid_audio_mode(tmp_path) -> None:
    try:
        generate_calls(GenerateConfig(n_calls=1, audio_mode="bad"), tmp_path)
    except ValueError as exc:
        assert "audio_mode" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_run_metadata_is_written(tmp_path) -> None:
    generate_calls(GenerateConfig(n_calls=1, seed=1, audio_mode="none"), tmp_path)
    metadata = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert metadata["config"]["n_calls"] == 1
    assert metadata["package_version"] == "0.1.8"
    assert len(metadata["manifest_sha256"]) == 64


def test_default_audio_mode_is_safe() -> None:
    assert GenerateConfig().audio_mode == "none"


def test_invalid_config_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="n_calls"):
        generate_calls(GenerateConfig(n_calls=-1), tmp_path)
    with pytest.raises(ValueError, match="seed"):
        generate_calls(GenerateConfig(seed=-1), tmp_path)
    with pytest.raises(ValueError, match="packet_loss_rate"):
        generate_calls(GenerateConfig(packet_loss_rate=1.5), tmp_path)
    with pytest.raises(ValueError, match="clean_probability"):
        generate_calls(GenerateConfig(clean_probability=-0.1), tmp_path)
