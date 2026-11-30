"""The extractor contract (PLAN.md §5.2) and image normalisation (§5.4).

Extractors and renderers take a local Path; document_reader.fetch_to_path is the storage boundary.
"""

import io
from dataclasses import dataclass, field

from PIL import Image, ImageOps

from app.extractors.figures import Skip

VISION_MAX_EDGE = 2048  # long edge, in pixels, of an image sent to the vision model (fingerprinted)


@dataclass(frozen=True)
class ExtractedText:
    unit: int  # page / slide / section / sheet ordinal, 1-based
    text: str
    locator: dict  # citation locator, e.g. {"page": 7}
    heading_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedTable:
    unit: int
    header: list[str]
    rows: list[list[str]]
    lead_in: str  # text printed just before the table (caption, intro sentence)
    locator: dict


@dataclass
class FigureCandidate:
    unit: int
    figure_locator: dict  # renderer input (shapes in §5.4)
    locator: dict  # citation locator
    image_hash: str
    caption: str  # nearby text, never empty (fallback label)
    area: float  # drawn area in pt²; vision priority


@dataclass(frozen=True)
class OcrPageCandidate:
    """A PDF page without a usable text layer (a scan, or text drawn as outlines)."""

    unit: int
    page: int  # 1-based, as render_ocr_page takes it
    image_hash: str  # sha256 of the page rendered for OCR: the transcription cache key
    locator: dict


@dataclass
class Extraction:
    units: int
    texts: list[ExtractedText]
    tables: list[ExtractedTable]
    figures: list[FigureCandidate]
    skips: list[Skip]  # every dropped figure candidate, with its reason
    warnings: list[str]
    ocr_pages: list[OcrPageCandidate] = field(default_factory=list)  # transcribed at ingest, not here


def prepare_for_vision(data: bytes) -> tuple[bytes, str]:
    """Image bytes for a vision call and their MIME type. JPEG stays JPEG (quality 90); anything
    else becomes PNG, which keeps line art lossless."""
    image, is_jpeg = _normalised(data, VISION_MAX_EDGE)
    if is_jpeg:
        return _encoded(image, "JPEG", quality=90), "image/jpeg"
    return _encoded(image, "PNG"), "image/png"


def encode_webp(data: bytes, max_edge: int, quality: int) -> bytes:
    """A client copy of a figure: normalised like the vision copy, then WebP."""
    image, _ = _normalised(data, max_edge)
    return _encoded(image, "WEBP", quality=quality)


def _normalised(data: bytes, max_edge: int) -> tuple[Image.Image, bool]:
    """Decoded in memory, so the stored original is never written: EXIF rotation applied, long
    edge cut to max_edge, transparency flattened onto white. Also says whether it was a JPEG."""
    with Image.open(io.BytesIO(data)) as image:
        is_jpeg = image.format == "JPEG"
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    rgba.thumbnail((max_edge, max_edge))
    flat = Image.new("RGB", rgba.size, "white")
    flat.paste(rgba, mask=rgba.getchannel("A"))
    return flat, is_jpeg


def _encoded(image: Image.Image, image_format: str, **options: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, image_format, **options)
    return buffer.getvalue()
