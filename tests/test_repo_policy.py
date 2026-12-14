"""Enforce the public-repo promises: no company names, PII, or media bytes."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Constructed from fragments so this test file does not match itself.
DENYLIST = [
    "voda" + "fone",
    "vitel" + "co",
    "turkc" + "ell",
    "türk" + "cell",
    "turk" + "telekom",
    "türk" + " telekom",
    "super" + "online",
    "tt" + "net",
    "ave" + "a",
]

MEDIA_SUFFIXES = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".parquet",
    ".arrow",
    ".onnx",
    ".safetensors",
    ".pt",
    ".bin",
    ".ckpt",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".mov",
    ".npy",
    ".npz",
    ".zip",
    ".h5",
    ".hdf5",
}

PHONE_RE = re.compile(r"\+90\s?\d{3}\s?\d{3}\s?\d{2}\s?\d{2}")
LOCAL_PHONE_RE = re.compile(r"\b0\s?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}\b")
TCKN_RE = re.compile(r"\b[1-9]\d{10}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _files() -> list[Path]:
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [path for path in ROOT.rglob("*") if path.is_file()]
    return [ROOT / line for line in output.splitlines() if line]


def test_no_media_or_model_bytes_are_tracked() -> None:
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in _files()
        if path.suffix.lower() in MEDIA_SUFFIXES
    ]
    assert offenders == []


def test_no_company_names_in_text_files() -> None:
    offenders: list[str] = []
    for path in _files():
        if path.suffix.lower() in MEDIA_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        for term in DENYLIST:
            if re.search(rf"\b{re.escape(term)}\b", text):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}: {term}")
    assert offenders == []


def test_no_obvious_pii_patterns() -> None:
    offenders: list[str] = []
    for path in _files():
        if path.suffix.lower() in MEDIA_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern, label in (
            (PHONE_RE, "phone"),
            (LOCAL_PHONE_RE, "local_phone"),
            (TCKN_RE, "tckn"),
            (EMAIL_RE, "email"),
        ):
            if pattern.search(text):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}: {label}")
    assert offenders == []


def test_no_large_tracked_files() -> None:
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in _files()
        if path.exists() and path.stat().st_size > 2_000_000
    ]
    assert offenders == []
