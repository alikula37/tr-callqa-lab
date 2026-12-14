import numpy as np

from tr_callqa.audio.vad import speech_regions, speech_regions_from_file
from tr_callqa.audio.wav import write_pcm16


def test_vad_finds_speech_region() -> None:
    sr = 16_000
    silence = np.zeros(sr // 2, dtype=np.float32)
    speech = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr).astype(np.float32)
    signal = np.concatenate([silence, speech, silence])
    regions = speech_regions(signal, sr)
    assert regions
    assert 0.4 <= regions[0][0] <= 0.6
    assert 0.9 <= regions[0][1] <= 1.1


def test_vad_empty_signal() -> None:
    assert speech_regions(np.zeros(0, dtype=np.float32), 16_000) == []


def test_vad_all_silence() -> None:
    assert speech_regions(np.zeros(16_000, dtype=np.float32), 16_000) == []


def test_vad_from_file(tmp_path) -> None:
    sr = 8_000
    signal = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32)
    path = write_pcm16(tmp_path / "tone.wav", signal, sr)
    regions = speech_regions_from_file(path)
    assert regions
