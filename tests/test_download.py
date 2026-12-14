import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "download_data", ROOT / "scripts" / "download_data.py"
)
assert SPEC and SPEC.loader
DOWNLOAD = importlib.util.module_from_spec(SPEC)
sys.modules["download_data"] = DOWNLOAD
SPEC.loader.exec_module(DOWNLOAD)

MANIFEST = ROOT / "data" / "manifests" / "sources.yaml"


def _sources() -> list[dict]:
    return DOWNLOAD.load_sources(MANIFEST)


def test_all_selects_only_included() -> None:
    selected = DOWNLOAD.select_sources(_sources(), "all", include_excluded=False)
    ids = {source["id"] for source in selected}
    assert ids == {
        "atasoglu_turkish_emotional_speech_11h",
        "emreseyhan_turkish_customer_service",
        "rsgoksel_turkish_asr_benchmark",
    }


def test_excluded_source_is_refused_by_default() -> None:
    with pytest.raises(SystemExit, match="excluded"):
        DOWNLOAD.select_sources(
            _sources(),
            "issai_turkish_speech_corpus",
            include_excluded=False,
        )


def test_excluded_source_can_be_selected_explicitly() -> None:
    selected = DOWNLOAD.select_sources(
        _sources(),
        "issai_turkish_speech_corpus",
        include_excluded=True,
    )
    assert selected[0]["id"] == "issai_turkish_speech_corpus"


def test_unpinned_source_is_refused_even_when_explicit(tmp_path) -> None:
    source = next(item for item in _sources() if item["id"] == "issai_turkish_speech_corpus")
    with pytest.raises(SystemExit, match="pinned revision"):
        DOWNLOAD.download_one(source, tmp_path, dry_run=True)


def test_pinned_source_dry_run() -> None:
    source = next(
        item for item in _sources() if item["id"] == "atasoglu_turkish_emotional_speech_11h"
    )
    result = DOWNLOAD.download_one(source, Path("tmp"), dry_run=True)
    assert result["status"] == "dry_run"
    assert len(result["revision"]) == 40


def test_download_one_calls_downloader(tmp_path) -> None:
    source = next(
        item for item in _sources() if item["id"] == "atasoglu_turkish_emotional_speech_11h"
    )
    calls = {}

    def fake_downloader(**kwargs):
        calls.update(kwargs)

    result = DOWNLOAD.download_one(
        source,
        tmp_path,
        dry_run=False,
        downloader=fake_downloader,
    )
    assert result["status"] == "downloaded"
    assert calls["repo_id"] == source["access"]["identifier"]
    assert calls["revision"] == source["access"]["revision"]
    assert calls["allow_patterns"] == source["download"]["allow_patterns"]
