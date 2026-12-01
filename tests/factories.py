"""In-memory test data (PLAN.md §6.0): settings, credentials and every test document.

No binary fixtures are committed; spoofed files are made by renaming bytes.
"""

import io
import zipfile
from pathlib import Path
from typing import Any

import docx
import numpy as np
import openpyxl
import pptx
import pymupdf
from bson import ObjectId
from openpyxl.drawing.image import Image as SheetImage
from PIL import Image
from pptx.util import Inches

from app.config import Settings

TENANT = "TAMARA"
TEST_DB = "DOCUMENTATION_TAMARA"  # TENANT_DB_PREFIX + TENANT
DOC_ID = "6650f0c2e4b0a1b2c3d4e5f6"
OTHER_DOC_ID = "6650f0c2e4b0a1b2c3d4e5f7"
S3_HOST = "s3.amazonaws.com"

TEST_VALUES: dict[str, Any] = {
    "app_env": "test",
    "mongodb_uri": "mongodb://offline.invalid:27017",
    "openai_api_key": "",  # never a real key, even if the shell exports one: tests inject FakeOpenAI
    "vision_concurrency": 1,  # a deterministic vision call order; mongomock is not thread-safe either
    "clamav_host": "",  # never a real scanner, even if the shell exports one
}


def make_settings(upload_dir: Path, **overrides: Any) -> Settings:
    """Settings that never read .env."""
    return Settings(_env_file=None, **{**TEST_VALUES, "upload_dir": upload_dir, **overrides})


def seed_document(mongo: Any, document_id: str = DOC_ID, *, db: str = TEST_DB, **fields: Any) -> None:
    """A partner `documents` row, as the partner's backend creates it before queueing the file."""
    mongo[db]["documents"].insert_one({"_id": ObjectId(document_id), "name": "test document", "isDeleted": False, **fields})


WRITTEN_FIELDS = ("embeddingStatus", "documentParsedStatus", "embeddingSkipReason", "summary")


def document_status(mongo: Any, document_id: str = DOC_ID, *, db: str = TEST_DB) -> dict[str, Any]:
    """The four fields this service writes on a partner document."""
    doc = mongo[db]["documents"].find_one({"_id": ObjectId(document_id)})
    return {name: doc[name] for name in WRITTEN_FIELDS if name in doc}


def temp_files(upload_dir: Path) -> list[Path]:
    """Whatever an ingest left under <upload_dir>/.tmp/: always nothing."""
    tmp = upload_dir / ".tmp"
    return list(tmp.iterdir()) if tmp.exists() else []


OLE2_BYTES = bytes.fromhex("D0CF11E0A1B11AE1") + bytes(504)
ZERO_PAGE_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"
)
CORRUPT_PDF = b"%PDF-1.4\n" + b"\x00garbage" * 10


def pdf_bytes(pages: int = 1, **save_options: Any) -> bytes:
    with pymupdf.open() as doc:
        for number in range(pages):
            doc.new_page().insert_text((72, 72), f"Page {number + 1}")
        return doc.tobytes(**save_options)


def encrypted_pdf_bytes() -> bytes:
    return pdf_bytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner-pw", user_pw="user-pw")


def _saved(document: Any) -> bytes:
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def docx_bytes() -> bytes:
    document = docx.Document()
    document.add_paragraph("Hello from a test document.")
    return _saved(document)


def pptx_bytes() -> bytes:
    presentation = pptx.Presentation()
    presentation.slides.add_slide(presentation.slide_layouts[0])
    return _saved(presentation)


def xlsx_bytes() -> bytes:
    return _saved(openpyxl.Workbook())


def image_bytes(image_format: str, size: tuple[int, int] = (8, 8)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format=image_format)
    return buffer.getvalue()


TABLE_ROWS = [["Region", "Q1", "Q2"], ["EU", "1.2", "1.4"], ["US", "2.0", "2.3"]]


def checker_pixmap(side: int = 200, square: int = 20) -> pymupdf.Pixmap:
    """A gray checkerboard: enough ink and edges to pass every raster gate."""
    array = (np.indices((side, side)).sum(axis=0) // square % 2 * 255).astype(np.uint8)
    return pymupdf.Pixmap(pymupdf.csGRAY, side, side, array.tobytes(), 0)


def report_pdf_bytes(intro: str = "Revenue grew in every region this quarter, led by Europe.") -> bytes:
    """Page 1: a heading, a paragraph and a ruled table under its "Table 1" line. Page 2: a raster
    checkerboard and a vector bar chart, each with a caption line below. `intro` varies the bytes."""
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Quarterly report", fontsize=18)
        page.insert_textbox(pymupdf.Rect(72, 90, 523, 160), f"{intro} The figures below summarise it.", fontsize=11)
        page.insert_text((72, 190), "Table 1: Revenue by region", fontsize=11)
        for r, row in enumerate(TABLE_ROWS):
            for c, cell in enumerate(row):
                rect = pymupdf.Rect(72 + 120 * c, 200 + 20 * r, 192 + 120 * c, 220 + 20 * r)
                page.draw_rect(rect, color=(0, 0, 0), width=0.5)
                page.insert_text((rect.x0 + 6, rect.y0 + 14), cell, fontsize=10)
        page = document.new_page()
        page.insert_text((72, 72), "The checker figure below shows the test pattern.", fontsize=11)
        page.insert_image(pymupdf.Rect(72, 100, 272, 300), pixmap=checker_pixmap())
        page.insert_text((72, 320), "Figure 1: Checker pattern", fontsize=10)
        shape = page.new_shape()
        for i, height in enumerate((60, 90, 40, 75)):
            x = 360 + 30 * i
            shape.draw_rect(pymupdf.Rect(x, 300 - height, x + 20, 300))
            shape.finish(fill=(0.2, 0.4, 0.8), color=None)
            page.insert_text((x + 6, 312), "ABCD"[i], fontsize=9)
        shape.commit()
        page.insert_text((72, 520), "Figure 2: Revenue bars by quarter.", fontsize=10)
        return document.tobytes()


PROSE = "Native text page with plenty of selectable words, well past the fifty character threshold."


def scan_page(document: Any, *, square: int = 20, footer: str | None = None) -> None:
    """A full-page raster as a scanner writes it; `footer` adds a short selectable line."""
    page = document.new_page()
    page.insert_image(page.rect, pixmap=checker_pixmap(400, square))
    if footer:
        page.insert_text((72, 820), footer, fontsize=8)


def prose_page(document: Any, text: str = PROSE) -> None:
    document.new_page().insert_textbox(pymupdf.Rect(72, 72, 523, 300), text, fontsize=11)


def hybrid_pdf_bytes() -> bytes:
    """Page 1: selectable prose. Page 2: a scan without a text layer."""
    with pymupdf.open() as document:
        prose_page(document)
        scan_page(document)
        return document.tobytes()


def gallery_pdf_bytes() -> bytes:
    """One page, three captioned raster figures with distinct pixels, largest drawn first."""
    with pymupdf.open() as document:
        page = document.new_page()
        for number, (top, side, square) in enumerate(((60, 240, 20), (330, 160, 10), (520, 100, 25)), start=1):
            page.insert_image(pymupdf.Rect(72, top, 72 + side, top + side), pixmap=checker_pixmap(200, square))
            page.insert_text((72, top + side + 14), f"Figure {number}: pattern {square}", fontsize=10)
        return document.tobytes()


def soft_mask_pdf_bytes() -> bytes:
    """A wordless page with one figure: black ink whose shape lives only in its soft mask."""
    side = 40
    alpha = [255 if 10 <= i % side < 30 else 0 for i in range(side * side)]
    ink = pymupdf.Pixmap(pymupdf.csRGB, side, side, b"".join(bytes((0, 0, 0, a)) for a in alpha), 1)
    with pymupdf.open() as document:
        document.new_page().insert_image(pymupdf.Rect(100, 100, 300, 300), pixmap=ink)
        return document.tobytes()


def rgba_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    """Left half fully transparent, right half opaque red."""
    image = Image.new("RGBA", size, (255, 0, 0, 255))
    image.paste((0, 0, 0, 0), (0, 0, size[0] // 2, size[1]))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def exif_jpeg_bytes(size: tuple[int, int] = (80, 40), orientation: int = 6) -> bytes:
    """A JPEG whose EXIF Orientation says "rotate 90° clockwise for display" (6)."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    Image.new("RGB", size, "blue").save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def zip_bytes(entries: dict[str, bytes]) -> bytes:
    """A zip with exactly these member names (ZipInfo keeps `..`, `/` and `\\` as given)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            info = zipfile.ZipInfo("placeholder")
            info.filename = name
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return buffer.getvalue()


def ooxml_variant(data: bytes, **parts: bytes) -> bytes:
    """A copy of an Office package with parts added or replaced: name=bytes, `__` for `/`."""
    with zipfile.ZipFile(io.BytesIO(data)) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    return zip_bytes(entries | {name.replace("__", "/"): value for name, value in parts.items()})


def pdf_with_open_action(action: str, *, link: bool = False) -> bytes:
    """A one-page PDF whose catalog /OpenAction is `action` (PAGE stands for the page's xref)."""
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "A page with an action.")
        if link:
            page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(72, 60, 200, 80), "uri": "https://example.com"})
        document.xref_set_key(document.pdf_catalog(), "OpenAction", action.replace("PAGE", str(page.xref)))
        return document.tobytes()


def checker_png(side: int = 200, square: int = 20) -> bytes:
    """A gray checkerboard PNG: passes every noise rule."""
    array = (np.indices((side, side)).sum(axis=0) // square % 2 * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def flat_png(size: tuple[int, int] = (100, 100), color: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def deck_pptx_bytes() -> bytes:
    """Slide 1: title, text box, notes, a table and the same picture twice. Slides 2-4: one logo
    each, the same pixels on three slides (boilerplate). Slide 5: a too-small picture."""
    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "Revenue overview"
    slide.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1)).text_frame.text = "Revenue grew in Europe."
    table = slide.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
    for (row, column), text in {(0, 0): "Region", (0, 1): "Q1", (1, 0): "EU", (1, 1): "1.2"}.items():
        table.cell(row, column).text = text
    group = slide.shapes.add_group_shape()
    for left in (5, 6):
        group.shapes.add_picture(io.BytesIO(checker_png()), Inches(left), Inches(1))
    slide.notes_slide.notes_text_frame.text = "Mention the EU."
    for _ in range(3):
        presentation.slides.add_slide(presentation.slide_layouts[6]).shapes.add_picture(io.BytesIO(checker_png(square=10)), 0, 0)
    presentation.slides.add_slide(presentation.slide_layouts[6]).shapes.add_picture(io.BytesIO(flat_png((10, 10), "black")), 0, 0)
    return _saved(presentation)


def book_xlsx_bytes() -> bytes:
    """Sheet Revenue: a table with an empty row and an empty trailing column; sheet Empty; one
    picture under xl/media/."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Revenue"
    for row in (["Region", "Q1", None], [None, None, None], ["EU", 1.2, None], ["US", 2, None]):
        sheet.append(row)
    sheet.add_image(SheetImage(io.BytesIO(checker_png())), "E2")
    workbook.create_sheet("Empty")
    return _saved(workbook)


def letter_docx_bytes() -> bytes:
    """A preamble, section "Results" with a table under its lead-in, subsection "Details" with a
    captioned picture and a too-small one."""
    document = docx.Document()
    document.add_paragraph("Preamble text.")
    document.add_heading("Results", 1)
    document.add_paragraph("Revenue grew.")
    document.add_paragraph("Table 1: Revenue by region")
    table = document.add_table(rows=2, cols=2)
    for (row, column), text in {(0, 0): "Region", (0, 1): "Q1", (1, 0): "EU", (1, 1): "1.2"}.items():
        table.cell(row, column).text = text
    document.add_heading("Details", 2)
    document.add_picture(io.BytesIO(checker_png()))
    document.add_paragraph("Figure 1: Checker pattern")
    document.add_picture(io.BytesIO(flat_png((10, 10), "black")))
    return _saved(document)


def png(array: Any) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def qr_png() -> bytes:
    """25x25 modules: three finder patterns and seeded noise, as tests/test_figures.py draws them."""
    grid = np.random.default_rng(1).random((25, 25)) < 0.5
    finder = np.ones((7, 7), bool)
    finder[1:6, 1:6] = False
    finder[2:5, 2:5] = True
    for y, x in ((0, 0), (0, 18), (18, 0)):
        grid[max(y - 1, 0) : y + 8, max(x - 1, 0) : x + 8] = False
        grid[y : y + 7, x : x + 7] = finder
    return png(np.pad(np.kron(~grid, np.ones((8, 8))) * 255, 32, constant_values=255))


def blank_pdf_bytes() -> bytes:
    """One empty page: nothing to extract."""
    with pymupdf.open() as document:
        document.new_page()
        return document.tobytes()
