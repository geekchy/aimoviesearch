"""Image helpers."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image


def create_thumbnail(
    image_path: Path,
    thumbnail_path: Path,
    *,
    size: tuple[int, int] = (320, 180),
) -> Path:
    """Create a thumbnail image."""

    thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        image.thumbnail(size)
        image.save(thumbnail_path)
    return thumbnail_path


def copy_or_placeholder(source_path: Path, destination_path: Path) -> Path:
    """Copy an image if possible."""

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination_path)
    return destination_path


def get_image_size(image_path: Path) -> tuple[int | None, int | None]:
    """Read image dimensions from disk."""

    try:
        with Image.open(image_path) as image:
            return image.width, image.height
    except Exception:
        return None, None
