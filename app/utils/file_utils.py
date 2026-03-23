"""Filesystem helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    """Create a directory and return it."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def compute_file_sha1(path: Path) -> str:
    """Return SHA1 for a file."""

    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_slug(value: str) -> str:
    """Convert text into a filesystem-safe slug."""

    cleaned = [
        ch.lower() if ch.isalnum() else "_"
        for ch in value.strip()
    ]
    slug = "".join(cleaned).strip("_")
    return slug or "item"


def write_json(path: Path, payload: Any) -> None:
    """Write JSON with UTF-8 encoding."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_json(path: Path, default: Any) -> Any:
    """Read JSON or return a default payload."""

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
