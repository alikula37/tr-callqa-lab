"""Download a few public Turkish speech samples and write an ASR manifest."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "atasoglu/turkish-emotional-speech-11h"
SERVER = (
    "https://datasets-server.huggingface.co/first-rows"
    f"?dataset={DATASET.replace('/', '%2F')}&config=default&split=train"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "processed" / "asr_samples",
    )
    args = parser.parse_args()

    with urllib.request.urlopen(SERVER, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, row in enumerate(payload["rows"][: args.n]):
        item = row["row"]
        audio_url = item["audio"][0]["src"]
        audio_path = args.out / f"sample_{index:03d}.flac"
        urllib.request.urlretrieve(audio_url, audio_path)
        manifest.append(
            {
                "audio_path": str(audio_path),
                "text": item["text"],
                "emotion": item.get("emotion", ""),
                "speaker": item.get("speaker", ""),
            }
        )

    path = args.out / "manifest.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out": str(path), "n": len(manifest)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    main()
