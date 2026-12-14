"""Generate synthetic Turkish call-center calls.

Examples:
    python scripts/generate_calls.py --n 50
    python scripts/generate_calls.py --n 12 --audio-mode tone
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.audio.tts import WavClipTTS  # noqa: E402
from tr_callqa.data.synthetic import GenerateConfig, generate_calls  # noqa: E402


def _clips(directory: Path | None) -> list[Path]:
    if directory is None:
        return []
    return sorted(directory.glob("*.wav"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "synthetic_calls")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--audio-mode", choices=["tone", "none", "clips"], default="none")
    parser.add_argument("--snr-db", type=float, default=20.0)
    parser.add_argument("--packet-loss", type=float, default=0.01)
    parser.add_argument("--clean-probability", type=float, default=0.55)
    parser.add_argument("--agent-clips", type=Path, default=None)
    parser.add_argument("--customer-clips", type=Path, default=None)
    args = parser.parse_args()

    if args.n < 0:
        parser.error("--n must be >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    if not 0.0 <= args.packet_loss <= 1.0:
        parser.error("--packet-loss must be in [0, 1]")
    if not 0.0 <= args.clean_probability <= 1.0:
        parser.error("--clean-probability must be in [0, 1]")

    backend = None
    if args.audio_mode == "clips":
        agent_clips = _clips(args.agent_clips)
        customer_clips = _clips(args.customer_clips)
        if not agent_clips or not customer_clips:
            parser.error("--audio-mode clips requires non-empty --agent-clips and --customer-clips")
        backend = WavClipTTS(clips={"agent": agent_clips, "customer": customer_clips})

    config = GenerateConfig(
        n_calls=args.n,
        seed=args.seed,
        audio_mode=args.audio_mode,
        snr_db=args.snr_db,
        packet_loss_rate=args.packet_loss,
        clean_probability=args.clean_probability,
    )
    calls = generate_calls(config, args.out, tts_backend=backend)

    summary = {
        "out": str(args.out),
        "n_calls": len(calls),
        "audio_mode": args.audio_mode,
        "clean_calls": sum(1 for call in calls if not call.defects),
        "defective_calls": sum(1 for call in calls if call.defects),
        "domains": sorted({call.domain for call in calls}),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
