"""Standalone PNG, JPEG and WebP uploads (PLAN.md §5.3): the whole file is one figure.

No noise filters, since the upload was deliberate. EXIF rotation, transparency and downscaling
are applied in memory when the image is summarised or served (base.prepare_for_vision,
base.encode_webp); the stored file is never modified.
"""

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from app.config import Settings
from app.extractors.base import Extraction, FigureCandidate


def extract(path: Path, filename: str, settings: Settings) -> Extraction:
    with Image.open(path) as image:
        width, height = image.size
    figure = FigureCandidate(
        unit=1,
        figure_locator={"kind": "image"},
        locator={"image": True},
        image_hash=hashlib.sha256(path.read_bytes()).hexdigest(),  # same bytes, same cached summary
        caption=f"image file {filename}",
        area=float(width * height),
    )
    return Extraction(units=1, texts=[], tables=[], figures=[figure], skips=[], warnings=[])


def render_figure(path: Path, figure_locator: dict[str, Any]) -> bytes:
    return path.read_bytes()
