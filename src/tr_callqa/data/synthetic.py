"""Generate reproducible synthetic Turkish call-center calls."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from tr_callqa import __version__
from tr_callqa.audio.channel import simulate_telephone_channel
from tr_callqa.audio.tts import ToneTTS, TTSBackend
from tr_callqa.audio.wav import write_pcm16
from tr_callqa.data.scenarios import SCENARIOS, choose_defects, generate_dialogue
from tr_callqa.data.schema import Call, Turn

AUDIO_MODES = ("tone", "none", "clips")


@dataclass(frozen=True)
class GenerateConfig:
    n_calls: int = 10
    seed: int = 7
    audio_mode: str = "none"
    sample_rate: int = 16_000
    gap_s: float = 0.35
    snr_db: float = 20.0
    packet_loss_rate: float = 0.01
    clean_probability: float = 0.55


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


def _manifest_hash() -> str | None:
    manifest = Path(__file__).resolve().parents[3] / "data" / "manifests" / "sources.yaml"
    if not manifest.exists():
        return None
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def _run_metadata(config: GenerateConfig) -> dict:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "config": asdict(config),
        "package_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "git_commit": _git_commit(),
        "manifest_sha256": _manifest_hash(),
    }


def _validate_config(config: GenerateConfig) -> None:
    if config.n_calls < 0:
        raise ValueError("n_calls must be >= 0")
    if config.seed < 0:
        raise ValueError("seed must be >= 0")
    if not 0.0 <= config.packet_loss_rate <= 1.0:
        raise ValueError("packet_loss_rate must be in [0, 1]")
    if not 0.0 <= config.clean_probability <= 1.0:
        raise ValueError("clean_probability must be in [0, 1]")
    if config.sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if config.gap_s < 0.0:
        raise ValueError("gap_s must be >= 0")


def _render_turns(
    turns: list[Turn],
    tts: TTSBackend,
    gap_s: float,
) -> tuple[np.ndarray, int, list[Turn]]:
    sample_rate = tts.sample_rate
    gap = np.zeros(max(1, int(gap_s * sample_rate)), dtype=np.float32)
    chunks: list[np.ndarray] = []
    rendered: list[Turn] = []
    cursor = 0.0

    for index, turn in enumerate(turns):
        samples = np.asarray(tts.synthesize(turn.text, turn.role), dtype=np.float32)
        if index > 0:
            chunks.append(gap)
            cursor += gap.size / sample_rate
        start = cursor
        chunks.append(samples)
        cursor += samples.size / sample_rate
        rendered.append(Turn(role=turn.role, text=turn.text, start_s=start, end_s=cursor))

    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio, sample_rate, rendered


def generate_calls(
    config: GenerateConfig,
    out_dir: str | Path,
    tts_backend: TTSBackend | None = None,
) -> list[Call]:
    _validate_config(config)
    if config.audio_mode not in AUDIO_MODES:
        raise ValueError(f"audio_mode must be one of {AUDIO_MODES}")
    if config.audio_mode == "clips" and tts_backend is None:
        raise ValueError("audio_mode='clips' requires a tts_backend")

    out = Path(out_dir)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    scenario_keys = list(SCENARIOS)
    calls: list[Call] = []

    for index in range(max(0, config.n_calls)):
        key = scenario_keys[index % len(scenario_keys)]
        seed = config.seed + index
        defects = choose_defects(seed, clean_probability=config.clean_probability)
        scenario, turns, defects = generate_dialogue(key, seed=seed, defects=defects)
        call_id = f"syn_{index:04d}_{key}"

        audio_path: str | None = None
        sample_rate = 8_000
        duration_s = 0.0

        if config.audio_mode != "none":
            backend = tts_backend or ToneTTS(sample_rate=config.sample_rate)
            audio, raw_sr, rendered = _render_turns(turns, backend, config.gap_s)
            audio, sample_rate = simulate_telephone_channel(
                audio,
                raw_sr,
                seed=seed,
                snr_db=config.snr_db,
                loss_rate=config.packet_loss_rate,
            )
            path = audio_dir / f"{call_id}.wav"
            write_pcm16(path, audio, sample_rate)
            audio_path = str(path.relative_to(out))
            turns = rendered
            duration_s = audio.size / sample_rate

        calls.append(
            Call(
                call_id=call_id,
                scenario=scenario.key,
                domain=scenario.domain,
                language="tr",
                turns=turns,
                defects=defects,
                audio_path=audio_path,
                sample_rate=sample_rate,
                duration_s=duration_s,
                seed=seed,
            )
        )

    write_calls_jsonl(calls, out / "calls.jsonl")
    (out / "run.json").write_text(
        json.dumps(_run_metadata(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return calls


def write_calls_jsonl(calls: list[Call], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for call in calls:
            handle.write(json.dumps(call.to_dict(), ensure_ascii=False) + "\n")
    return out


def load_calls_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
