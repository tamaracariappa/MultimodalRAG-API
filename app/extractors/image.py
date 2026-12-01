"""Standalone PNG, JPEG and WebP files: the whole file is one figure.

Before any vision call the picture goes through the noise rules Office pictures get
(ooxml.inspect_picture: figures.py's aspect, size, blank, ink, edge and QR checks). A picture
that fails one is refused as a permanent skip, so no vision call is ever paid for it. EXIF
rotation, transparency and downscaling are applied in memory when the image is summarised
(base.prepare_for_vision); the file itself is never modified.
"""

import hashlib
from pathlib import Path
from typing import Any

from app.config import Settings
from app.errors import AppError
from app.extractors.base import Extraction, FigureCandidate
from app.extractors.ooxml import inspect_picture

# A noise rule's reason -> the partner's embeddingSkipReason; every other reason is low_information.
SKIP_REASONS = {"blank": "blank_image", "near_blank": "blank_image", "qr_code": "qr_only"}


def extract(path: Path, filename: str, settings: Settings) -> Extraction:
    data = path.read_bytes()
    reason, area = inspect_picture(data)
    if reason:
        code = SKIP_REASONS.get(reason, "low_information")
        raise AppError(400, code, f"The image was not indexed ({reason.replace('_', ' ')}).")
    figure = FigureCandidate(
        unit=1,
        figure_locator={"kind": "image"},
        locator={"image": True},
        image_hash=hashlib.sha256(data).hexdigest(),
        caption=f"image file {filename}",
        area=area,
    )
    return Extraction(units=1, texts=[], tables=[], figures=[figure], skips=[], warnings=[])


def render_figure(path: Path, figure_locator: dict[str, Any]) -> bytes:
    return path.read_bytes()
