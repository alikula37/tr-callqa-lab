from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "sources.yaml"

ALLOWED_STATUS = {"verified", "declared_only", "mixed", "conflicting", "invalid"}
ALLOWED_PUBLIC = {"download_script_only", "no"}


def _sources() -> list[dict]:
    with MANIFEST.open("r", encoding="utf-8") as handle:
        return list(yaml.safe_load(handle)["sources"])


def test_manifest_is_valid() -> None:
    sources = _sources()
    ids = [source["id"] for source in sources]
    assert len(ids) == len(set(ids))

    for source in sources:
        assert source["id"]
        assert source["access"]["identifier"]
        assert source["license"]["spdx"]
        assert source["license"]["status"] in ALLOWED_STATUS
        assert source["usage"]["allowed_in_public_repo"] in ALLOWED_PUBLIC
        assert isinstance(source["content"]["audio_included"], bool)

        if source["usage"]["allowed_in_public_repo"] == "download_script_only":
            assert source["access"]["revision"], f"{source['id']} must pin a revision"
            assert source.get("download", {}).get("allow_patterns"), (
                f"{source['id']} must restrict downloaded files"
            )
        else:
            assert source["usage"]["default"] is False


def test_excluded_sources_are_documented() -> None:
    excluded = {
        source["id"] for source in _sources() if source["usage"]["allowed_in_public_repo"] == "no"
    }
    assert "issai_turkish_speech_corpus" in excluded
    assert "veripazari_tr_full_dataset" in excluded
    assert "anilosan15_synthetic_turkish_tts" in excluded
