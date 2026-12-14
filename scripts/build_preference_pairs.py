"""Build DPO/ORPO preference pairs from an E2/E3 response file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.steering.preferences import build_pairs, write_pairs_jsonl  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--treatment", default="empathy")
    parser.add_argument("--min-margin", type=float, default=0.5)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "processed" / "preference_pairs.jsonl",
    )
    args = parser.parse_args()

    pairs = build_pairs(
        _load_jsonl(args.responses),
        baseline=args.baseline,
        treatment=args.treatment,
        min_margin=args.min_margin,
    )
    write_pairs_jsonl(pairs, args.out)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "n_pairs": len(pairs),
                "baseline": args.baseline,
                "treatment": args.treatment,
                "min_margin": args.min_margin,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
