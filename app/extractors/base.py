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
    locator: dict  # citation locator, e.g. {"page": 7}, {"slide": 3, "title": "..."}, {"section": 2}
    heading_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedTable:
    unit: int
    header: list[str]
    rows: list[list[str]]
    lead_in: str  # text printed just before the table (caption, intro sentence)
    locator: dict
    records: bool = False  # chunked as `Column: value` lines, not Markdown (a wide CSV)


@dataclass
class FigureCandidate:
    unit: int
    figure_locator: dict  # renderer input: pdf_raster, pdf_vector, image or ooxml_media
    locator: dict  # citation locator
    image_hash: str
    caption: str  # nearby text, never empty (fallback label)
    area: float  # drawn area in pt² (PDF) or pixels (images, Office pictures); vision priority


@dataclass(frozen=True)
class OcrPageCandidate:
    """A PDF page without a usable text layer (a scan, or text drawn as outlines)."""

    unit: int
    page: int  # 1-based, as render_ocr_page takes it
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


def _normalised(data: bytes, max_edge: int) -> tuple[Image.Image, bool]:
    """Decoded in memory, so the stored original is never written: EXIF rotation applied, long
    edge cut to max_edge, transparency flattened onto white. Also says whether it was a JPEG.

    Every vision worker queues behind this on vision._PIXELS, and it holds the largest buffers of a
    512 MiB pod, so the image shrinks before any copy it can: no full-size RGBA conversion, a large
    JPEG decoded at 1/2 to 1/8 scale, and every replaced image closed at once."""
    with Image.open(io.BytesIO(data)) as image:
        is_jpeg = image.format == "JPEG"
        image.draft(None, (max_edge, max_edge))  # JPEG only; a no-op unless both edges are 2x max_edge
        ImageOps.exif_transpose(image, in_place=True)
    transparent = image.has_transparency_data
    if image.mode not in ("RGB", "L", "CMYK", "RGBA", "LA") or "transparency" in image.info:
        # Resizing reads "P" and "1" nearest-neighbour, and a "transparency" key names exact pixel
        # values a resize would blur: such an image converts at full size, before the shrink.
        full = image
        image = full.convert("RGBA" if transparent else "RGB")
        full.close()
    image.thumbnail((max_edge, max_edge))
    if transparent:
        flat = Image.new("RGB", image.size, "white")
        flat.paste(image, mask=image)  # an "RGBA" or "LA" mask is its alpha band
    elif image.mode != "RGB":
        flat = image.convert("RGB")
    else:
        return image, is_jpeg
    image.close()
    return flat, is_jpeg


def _encoded(image: Image.Image, image_format: str, **options: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, image_format, **options)
    return buffer.getvalue()
