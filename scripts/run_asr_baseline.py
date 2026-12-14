"""Run an ASR baseline over synthetic calls and write WER/CER metrics."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.asr.faster_whisper import FasterWhisperASR  # noqa: E402
from tr_callqa.asr.metrics import (  # noqa: E402
    character_error_rate,
    entity_recall,
    word_error_rate,
)
from tr_callqa.asr.mock import MockASR  # noqa: E402
from tr_callqa.asr.pipeline import reference_text  # noqa: E402
from tr_callqa.data.synthetic import load_calls_jsonl  # noqa: E402


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calls",
        type=Path,
        default=ROOT / "data" / "processed" / "synthetic_calls" / "calls.jsonl",
    )
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--backend", choices=["mock", "faster-whisper"], default="mock")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "E0_asr" / "baseline.json")
    args = parser.parse_args()

    root = args.root or args.calls.parent
    calls = load_calls_jsonl(args.calls)
    if args.backend == "mock":
        backend = MockASR(
            transcripts={
                call["audio_path"]: reference_text(call) for call in calls if call.get("audio_path")
            }
        )
    else:
        backend = FasterWhisperASR(
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
        )

    rows: list[dict] = []
    for call in calls:
        audio_path = call.get("audio_path")
        if not audio_path:
            continue
        result = backend.transcribe(root / audio_path)
        reference = reference_text(call)
        rows.append(
            {
                "call_id": call["call_id"],
                "scenario": call.get("scenario"),
                "defects": call.get("defects", []),
                "reference": reference,
                "hypothesis": result.text,
                "wer": round(word_error_rate(reference, result.text), 4),
                "cer": round(character_error_rate(reference, result.text), 4),
                "entity_recall": round(entity_recall(reference, result.text), 4),
                "model": result.model,
                "duration_s": round(result.duration_s, 3),
            }
        )

    payload = {
        "backend": args.backend,
        "model": rows[0]["model"] if rows else args.model,
        "n_calls": len(rows),
        "wer": _mean([row["wer"] for row in rows]),
        "cer": _mean([row["cer"] for row in rows]),
        "entity_recall": _mean([row["entity_recall"] for row in rows]),
        "calls": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "n_calls": payload["n_calls"],
                "wer": payload["wer"],
                "cer": payload["cer"],
                "entity_recall": payload["entity_recall"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
