"""Downsample ASR clips to 8 kHz and apply a mu-law round trip."""

from __future__ import annotations

import argparse
import audioop
import json
import wave
from pathlib import Path, PureWindowsPath

import av


def convert(src: Path, dst: Path, sample_rate: int = 8000) -> None:
    container = av.open(str(src))
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    pcm = bytearray()
    for frame in container.decode(stream):
        for out in resampler.resample(frame):
            pcm.extend(out.to_ndarray().tobytes())
    for out in resampler.resample(None):
        pcm.extend(out.to_ndarray().tobytes())
    container.close()

    encoded = audioop.lin2ulaw(bytes(pcm), 2)
    decoded = audioop.ulaw2lin(encoded, 2)
    with wave.open(str(dst), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(decoded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--sample-rate", type=int, default=8000)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    converted = []
    for row in rows:
        src = (
            args.audio_root / PureWindowsPath(row["audio_path"]).name
            if args.audio_root
            else Path(row["audio_path"])
        )
        dst = args.out_dir / f"{src.stem}_{args.sample_rate // 1000}k.wav"
        convert(src, dst, args.sample_rate)
        converted.append({**row, "audio_path": str(dst)})

    out = args.out_dir / "manifest.jsonl"
    out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in converted) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "n": len(converted)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
