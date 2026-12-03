"""PDF text, tables and figures with PyMuPDF (PLAN.md §5.3, §5.4), scanned-page detection, and
figure and page rendering.

PyMuPDF is not thread-safe: every call into it holds the process-wide MUPDF_LOCK, taken per page
and per render, so a figure request waits for one page of an ingest, never a whole document.
_squash, _inside, _lead_in, _caption and _raster_bytes are ported from the base pipeline.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf

from app.config import Settings
from app.extractors import figures
from app.extractors.base import (
    VISION_MAX_EDGE,
    ExtractedTable,
    ExtractedText,
    Extraction,
    FigureCandidate,
    OcrPageCandidate,
)
from app.rag.chunking import CAPTION_CHARS
from app.validation.uploads import MUPDF_LOCK

VECTOR_DRAWING_DPI = 180  # vector figure render resolution (fingerprinted)

# Scanned pages (fingerprinted). A page is sent to OCR when its text layer is shorter than
# OCR_MIN_PAGE_CHARS and it is not blank: one placed image covers OCR_RASTER_COVERAGE of it (a
# scan) or it holds OCR_MIN_DRAWINGS paths (text drawn as outlines).
OCR_MIN_PAGE_CHARS = 50
OCR_DPI = 180
OCR_RASTER_COVERAGE = 0.50
OCR_MIN_DRAWINGS = 20

# A PyMuPDF text block tuple: (x0, y0, x1, y1, text, block_no, block_type).
_BLOCK_Y0, _BLOCK_TEXT, _BLOCK_TYPE = 1, 4, 6
_TEXT_BLOCK = 0


def extract(path: Path, filename: str, settings: Settings) -> Extraction:
    """Per page: one text unit (table cells left out), its tables and its figure candidates, or,
    for a scanned page, only an OCR candidate."""
    with MUPDF_LOCK:
        document = pymupdf.open(path, filetype="pdf")
        units = document.page_count
    texts: list[ExtractedText] = []
    tables: list[ExtractedTable] = []
    records: list[dict[str, Any]] = []
    skips: list[figures.Skip] = []
    ocr_pages: list[OcrPageCandidate] = []
    try:
        # One get_image_info per page, read up front: a logo only repeats once every page is seen.
        page_images = []
        for number in range(units):
            with MUPDF_LOCK:
                page_images.append(document[number].get_image_info(xrefs=True))
        repeated = figures.repeated_hashes(page_images)
        for number in range(units):
            with MUPDF_LOCK:
                text, page_tables, page_records, ocr = _page(
                    document[number], page_images[number], repeated, settings.pdf_find_tables, skips
                )
                # MuPDF's object store keeps decoded images and fonts up to 256 MB by default, half
                # of a 512 MiB pod: emptied after every page, a long PDF never fills it.
                pymupdf.TOOLS.store_shrink(100)
            texts += [text] if text else []
            tables += page_tables
            records += page_records
            ocr_pages += [ocr] if ocr else []
    finally:
        with MUPDF_LOCK:
            document.close()
    records = figures.drop_repeated(records, skips)
    return Extraction(units, texts, tables, [_candidate(record, filename) for record in records], skips, [], ocr_pages)


def render_figure(path: Path, figure_locator: dict[str, Any]) -> bytes:
    """A figure's pixels: a raster at native resolution with its soft mask composited, or a vector
    drawing rendered at its DPI. Single expressions, so every MuPDF object dies under the lock."""
    with MUPDF_LOCK, pymupdf.open(path, filetype="pdf") as document:
        if figure_locator["kind"] == "pdf_vector":
            return (
                document[figure_locator["page"] - 1]
                .get_pixmap(dpi=figure_locator["render_dpi"], clip=figure_locator["bbox"], alpha=False)
                .tobytes("png")
            )
        return _raster_bytes(document, figure_locator["xref"])


def render_ocr_page(path: Path, page: int) -> bytes:
    """A scanned page (1-based) as PNG, for its OCR call."""
    with MUPDF_LOCK, pymupdf.open(path, filetype="pdf") as document:
        return _ocr_png(document[page - 1])


def _page(
    page: Any, infos: list[dict[str, Any]], repeated: set[str], find_tables: bool, skips: list[figures.Skip]
) -> tuple[ExtractedText | None, list[ExtractedTable], list[dict[str, Any]], OcrPageCandidate | None]:
    """One page, called with MUPDF_LOCK held. A scanned page is only noted: no tables and no
    figures, so its pixels are never billed or indexed twice, and it is rendered once, for OCR."""
    number = page.number + 1
    blocks = [block for block in page.get_text("blocks") if block[_BLOCK_TYPE] == _TEXT_BLOCK]
    if _needs_ocr(page, infos, blocks):
        return None, [], [], OcrPageCandidate(number, number, {"page": number})
    # The line finder builds tables from drawn rulings and a vector figure is drawn paths: a page
    # without drawings (prose) needs neither pass, and the finder's per-character scan is the cost.
    has_drawings = bool(page.get_cdrawings())
    # use_layout=False: by default PyMuPDF 2.2 loads its ONNX layout model and runs it on every
    # page, seconds each on a fraction of a CPU. The line-based finder alone keeps ruled tables.
    found = page.find_tables(use_layout=False).tables if find_tables and has_drawings else []
    boxes = [table.bbox for table in found]
    blocks = [block for block in blocks if not _inside(block, boxes)]
    tables = []
    for index, table in enumerate(found, start=1):
        rows = [[_squash(cell or "") for cell in row] for row in table.extract()]
        if rows:
            # The grid alone embeds badly against a question asked in prose: the "Table n: ..."
            # line and the sentence introducing it carry the words the question will use.
            lead_in = _squash(_lead_in(blocks, table.bbox[1], CAPTION_CHARS))
            tables.append(ExtractedTable(number, rows[0], rows[1:], lead_in, {"page": number, "table": index}))
    text = "\n\n".join(filter(None, (_squash(block[_BLOCK_TEXT]) for block in blocks)))
    # Rasters first, then vector drawings. A drawing that mostly sits on a table or a placed image
    # is its rulings or its frame, not a figure of its own.
    excluded = [*boxes, *(info["bbox"] for info in infos)]
    records = figures.raster_figures(page, infos, repeated, skips)
    if has_drawings:
        records += figures.vector_figures(page, excluded, skips, dpi=VECTOR_DRAWING_DPI)
    for record in records:
        record.update(page_number=number, caption=_caption(blocks, record["bbox"], CAPTION_CHARS))
    return (ExtractedText(number, text, {"page": number}) if text else None), tables, records, None


def _needs_ocr(page: Any, infos: list[dict[str, Any]], blocks: list[Any]) -> bool:
    """Almost no text layer, yet not blank: a placed image covers most of the page (a scan, maybe
    with a short selectable footer) or many paths are drawn (outlined text)."""
    if len(_squash(" ".join(block[_BLOCK_TEXT] for block in blocks))) >= OCR_MIN_PAGE_CHARS:
        return False
    rect = page.rect
    if any(abs(rect & pymupdf.Rect(info["bbox"])) >= OCR_RASTER_COVERAGE * abs(rect) for info in infos):
        return True
    return len(page.get_cdrawings()) >= OCR_MIN_DRAWINGS


def _ocr_png(page: Any) -> bytes:
    """The page at OCR_DPI, or smaller when its long edge would pass VISION_MAX_EDGE pixels (the
    vision copy is cut to that anyway): a huge MediaBox must not allocate gigabytes."""
    zoom = min(OCR_DPI / 72, VISION_MAX_EDGE / max(page.rect.width, page.rect.height, 1))
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")


def _candidate(record: dict[str, Any], filename: str) -> FigureCandidate:
    page, bbox = record["page_number"], record["bbox"]
    if record.get("extraction_method") == "vector_drawing":
        locator = {"kind": "pdf_vector", "page": page, "bbox": bbox, "render_dpi": record["render_dpi"]}
        kind = "vector figure"
    else:
        locator = {"kind": "pdf_raster", "page": page, "xref": record["xref"], "bbox": bbox}
        kind = "figure"
    # An unlabelled figure on a wordless page is still indexed, by page, never as an empty string.
    caption = record["caption"] or f"{kind} on page {page} of {filename}"
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    return FigureCandidate(page, locator, {"page": page}, record["image_hash"], caption, area)


def _raster_bytes(document: Any, xref: int) -> bytes:
    """The stored image bytes, or a PNG with the image's soft mask applied."""
    extracted = document.extract_image(xref)
    smask = extracted.get("smask", 0)
    if not smask:
        return extracted["image"]
    base = pymupdf.Pixmap(extracted["image"])
    mask = pymupdf.Pixmap(document.extract_image(smask)["image"])
    # Remove existing alpha channels before combining; the mask must be one gray channel.
    if base.alpha:
        base = pymupdf.Pixmap(base, 0)
    if mask.alpha:
        mask = pymupdf.Pixmap(mask, 0)
    if mask.n != 1:
        mask = pymupdf.Pixmap(pymupdf.csGRAY, mask)
    # A PDF /SMask may have its own resolution; both map onto the same image square, so scale the
    # mask, never the image.
    if (mask.width, mask.height) != (base.width, base.height):
        mask = pymupdf.Pixmap(mask, base.width, base.height)
    return pymupdf.Pixmap(base, mask).tobytes("png")


def _squash(text: str) -> str:
    """Collapse the newlines and padding PDF text blocks carry."""
    return re.sub(r"\s+", " ", text).strip()


def _inside(block: Sequence[Any], boxes: Sequence[Sequence[float]]) -> bool:
    """True when a block's centre falls inside a table rectangle: get_text("blocks") returns the
    cell text too, and without this every table would be indexed twice."""
    centre_x = (block[0] + block[2]) / 2
    centre_y = (block[1] + block[3]) / 2
    return any(x0 <= centre_x <= x1 and y0 <= centre_y <= y1 for x0, y0, x1, y1 in boxes)


def _lead_in(blocks: Sequence[Any], y: float, caption_chars: int) -> str:
    """The last caption_chars of page text printed above y, in the PDF's own content order."""
    return "".join(b[_BLOCK_TEXT] for b in blocks if b[_BLOCK_Y0] < y)[-caption_chars:]


def _caption(blocks: Sequence[Any], bbox: Sequence[float], caption_chars: int) -> str:
    """A figure's words: the page text ending above it and starting below it (no OCR)."""
    after = "".join(b[_BLOCK_TEXT] for b in blocks if b[_BLOCK_Y0] >= bbox[3])
    return _squash(f"{_lead_in(blocks, bbox[1], caption_chars)} {after[:caption_chars]}")
