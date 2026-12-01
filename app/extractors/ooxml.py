"""Pictures embedded in Office files (.pptx, .xlsx, .docx): figures.py's noise rules applied to
the package's media parts, and rendering a picture back from its zip member.

CPU only. In order, as for PDF rasters: the same pixels in REPEAT_PAGES or more units are
boilerplate; the same picture twice in one unit is indexed once; then a side under MIN_PIXELS
or an aspect past MAX_ASPECT; then flat pixels and alpha; then the thumbnail's ink, edges and
QR finder patterns. Pictures Pillow cannot decode (EMF/WMF off Windows, SVG) are skipped: the
vision path could not send them either.
"""

import hashlib
import io
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from app.extractors import figures
from app.extractors.base import FigureCandidate
from app.extractors.figures import Skip
from app.validation.uploads import MUPDF_LOCK, unsafe_member


@dataclass(frozen=True)
class Placement:
    """One picture as placed in a unit (slide, section or workbook)."""

    unit: int
    member: str  # zip member, e.g. ppt/media/image1.png
    data: bytes
    locator: dict
    caption: str  # never empty


def media_figures(placements: list[Placement]) -> tuple[list[FigureCandidate], list[Skip]]:
    """The placements worth indexing as figure candidates; every other one becomes a Skip."""
    hashes = [hashlib.sha256(placement.data).hexdigest() for placement in placements]
    units: dict[str, set[int]] = defaultdict(set)
    for image_hash, placement in zip(hashes, placements):
        units[image_hash].add(placement.unit)
    kept: list[FigureCandidate] = []
    skipped: list[Skip] = []
    seen: set[tuple[int, str]] = set()
    for image_hash, placement in zip(hashes, placements):
        key = (placement.unit, image_hash)
        if len(units[image_hash]) >= figures.REPEAT_PAGES:
            reason, area = "boilerplate_repeated", 0.0
        elif key in seen:
            reason, area = "duplicate", 0.0
        else:
            reason, area = inspect_picture(placement.data)
        seen.add(key)
        if reason:
            skipped.append(Skip(placement.unit, "media", reason, ()))
            continue
        figure_locator = {"kind": "ooxml_media", "zip_member": placement.member}
        kept.append(FigureCandidate(placement.unit, figure_locator, placement.locator, image_hash, placement.caption, area))
    return kept, skipped


def render_figure(path: Path, figure_locator: dict[str, Any]) -> bytes:
    """A picture's stored bytes, read straight from the package. A member name that could leave
    the archive (zip-slip) is refused, although validation already rejects such packages."""
    member = figure_locator["zip_member"]
    if unsafe_member(member):
        raise ValueError(f"Unsafe zip member name: {member!r}")
    with zipfile.ZipFile(path) as archive:
        return archive.read(member)


def inspect_picture(data: bytes) -> tuple[str | None, float]:
    """Why a picture is not a figure (None when it may be one) and its area in pixels; also the
    gate for standalone image files (app/extractors/image.py)."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if max(width, height) > figures.MAX_ASPECT * min(width, height):
                return "extreme_aspect", 0.0
            if min(width, height) < figures.MIN_PIXELS:
                return "too_small", 0.0
            rgba = image.convert("RGBA")
    except Image.DecompressionBombError:
        return "too_large", 0.0
    except Exception:  # Pillow signals undecodable data with many exception types
        return "unsupported_format", 0.0
    with MUPDF_LOCK:  # figures.py reads PyMuPDF pixmaps; the alpha channel becomes its soft mask
        base = pymupdf.Pixmap(pymupdf.csRGB, width, height, rgba.convert("RGB").tobytes(), 0)
        mask = pymupdf.Pixmap(pymupdf.csGRAY, width, height, rgba.getchannel("A").tobytes(), 0)
        if figures._is_blank(base, mask):
            return "blank", 0.0
        return figures._content_reason(figures._gray(base, mask)), float(width * height)
