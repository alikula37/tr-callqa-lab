"""Run faster-whisper over a small Turkish clip manifest and write WER/CER."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.asr.faster_whisper import FasterWhisperASR  # noqa: E402
from tr_callqa.asr.metrics import (  # noqa: E402
    character_error_rate,
    word_error_rate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    backend = FasterWhisperASR(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
    )
    results = []
    for row in rows:
        audio_path = (
            args.audio_root / PureWindowsPath(row["audio_path"]).name
            if args.audio_root
            else row["audio_path"]
        )
        result = backend.transcribe(audio_path)
        results.append(
            {
                "audio_path": str(audio_path),
                "reference": row["text"],
                "hypothesis": result.text,
                "wer": round(word_error_rate(row["text"], result.text), 4),
                "cer": round(character_error_rate(row["text"], result.text), 4),
            }
        )

    payload = {
        "model": f"faster-whisper:{args.model}",
        "n": len(results),
        "wer": round(statistics.mean(item["wer"] for item in results), 4),
        "cer": round(statistics.mean(item["cer"] for item in results), 4),
        "samples": results,
        "caveat": "Eight synthetic/read Turkish utterances, not call-center audio.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("model", "n", "wer", "cer")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
