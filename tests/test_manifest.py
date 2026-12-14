import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "sources.yaml"

ALLOWED_STATUS = {"verified", "declared_only", "mixed", "conflicting", "invalid"}
ALLOWED_INCLUDED_STATUS = {"verified", "declared_only", "mixed"}
ALLOWED_PUBLIC = {"download_script_only", "no"}
ALLOWED_RISK = {"low", "medium", "high"}
SHA_RE = re.compile(r"[0-9a-f]{40}")


def _sources() -> list[dict]:
    with MANIFEST.open("r", encoding="utf-8") as handle:
        return list(yaml.safe_load(handle)["sources"])


def test_manifest_is_valid() -> None:
    sources = _sources()
    ids = [source["id"] for source in sources]
    identifiers = [source["access"]["identifier"] for source in sources]
    assert len(ids) == len(set(ids))
    assert len(identifiers) == len(set(identifiers))

    for source in sources:
        assert source["id"]
        assert source["access"]["identifier"]
        assert source["license"]["spdx"]
        assert source["license"]["status"] in ALLOWED_STATUS
        assert source["usage"]["allowed_in_public_repo"] in ALLOWED_PUBLIC
        assert isinstance(source["content"]["audio_included"], bool)
        assert source["risk"]["level"] in ALLOWED_RISK
        assert isinstance(source["risk"]["flags"], list)

        if source["usage"]["allowed_in_public_repo"] == "download_script_only":
            assert source["license"]["status"] in ALLOWED_INCLUDED_STATUS
            assert SHA_RE.fullmatch(source["access"]["revision"] or ""), source["id"]
            assert source.get("download", {}).get("allow_patterns"), (
                f"{source['id']} must restrict downloaded files"
            )
            if source["license"]["status"] == "mixed":
                assert "evaluation" in source["usage"]["intended"].lower()
                assert source["license"].get("subsets")
        else:
            assert source["usage"]["default"] is False
            assert source["license"]["status"] in {"conflicting", "invalid"}


def test_excluded_sources_are_documented() -> None:
    excluded = {
        source["id"] for source in _sources() if source["usage"]["allowed_in_public_repo"] == "no"
    }
    assert "issai_turkish_speech_corpus" in excluded
    assert "veripazari_tr_full_dataset" in excluded
    assert "anilosan15_synthetic_turkish_tts" in excluded
