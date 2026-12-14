"""Generate clean/defect counterfactual pairs and a manifest."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tr_callqa.data.pairs import build_pairs, write_pairs_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-pairs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "processed" / "synthetic_pairs_v1",
    )
    args = parser.parse_args()

    pairs = build_pairs(args.n_pairs, seed=args.seed)
    path = write_pairs_jsonl(pairs, args.out / "pairs.jsonl")
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "n_pairs": len(pairs),
        "n_calls": len(pairs) * 2,
        "defects": dict(Counter(pair.defect for pair in pairs)),
        "scenarios": dict(Counter(pair.scenario for pair in pairs)),
        "out": str(path),
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
