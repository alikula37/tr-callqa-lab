"""Download a pinned dataset from the manifest.

Raw data goes to data/raw/<source-id>/ and is gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "sources.yaml"


def load_sources(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return list(data.get("sources", []))


def select_sources(sources: list[dict], source_id: str, include_excluded: bool) -> list[dict]:
    if source_id == "all":
        return [
            source
            for source in sources
            if include_excluded or source.get("usage", {}).get("allowed_in_public_repo") != "no"
        ]
    selected = [source for source in sources if source["id"] == source_id]
    if not selected:
        known = ", ".join(source["id"] for source in sources)
        raise SystemExit(f"unknown source {source_id!r}; known: {known}")
    if not include_excluded and selected[0].get("usage", {}).get("allowed_in_public_repo") == "no":
        raise SystemExit(
            f"{source_id} is excluded by the data-license review. "
            "Pass --include-excluded only if you have independently cleared the rights."
        )
    return selected


def download_one(
    source: dict,
    out_root: Path,
    dry_run: bool,
    revision_override: str | None = None,
    downloader=None,
) -> dict:
    access = source["access"]
    if access.get("method") != "hf_hub":
        return {"id": source["id"], "status": "skipped", "reason": "not an hf_hub source"}

    identifier = access["identifier"]
    revision = revision_override or access.get("revision")
    if not revision:
        raise SystemExit(
            f"{source['id']} has no pinned revision. "
            "Pass --revision <commit-sha> only after clearing the rights."
        )
    patterns = source.get("download", {}).get("allow_patterns")
    target = out_root / source["id"]

    print(f"[{source['id']}] {identifier} @ {revision}")
    if dry_run:
        return {
            "id": source["id"],
            "status": "dry_run",
            "identifier": identifier,
            "revision": revision,
            "target": str(target),
        }

    if downloader is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise SystemExit("huggingface-hub is required: uv sync --extra data") from exc
        downloader = snapshot_download

    downloader(
        repo_id=identifier,
        repo_type="dataset",
        revision=revision,
        local_dir=target,
        allow_patterns=patterns,
    )
    return {
        "id": source["id"],
        "status": "downloaded",
        "identifier": identifier,
        "revision": revision,
        "target": str(target),
        "downloaded_at": datetime.now(UTC).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="all", help="source id or 'all'")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-excluded", action="store_true")
    parser.add_argument("--revision", default=None, help="override revision for every source")
    args = parser.parse_args()

    sources = load_sources(args.manifest)
    selected = select_sources(sources, args.source, args.include_excluded)
    args.out.mkdir(parents=True, exist_ok=True)

    results = [
        download_one(
            source,
            args.out,
            args.dry_run,
            revision_override=args.revision,
        )
        for source in selected
    ]
    if args.dry_run:
        print("dry-run: no manifest written")
        return 0

    record = args.out / "download_manifest.json"
    history = []
    if record.exists():
        try:
            history = json.loads(record.read_text(encoding="utf-8")).get("sources", [])
        except json.JSONDecodeError:
            history = []
    history.extend(results)
    record.write_text(
        json.dumps(
            {"run_at": datetime.now(UTC).isoformat(), "sources": history},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
