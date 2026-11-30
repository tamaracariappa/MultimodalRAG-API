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
from PIL import Image

from app.config import Settings

INGEST_KEY = "ingest-test-key-0123456789abcdef0123"
QUERY_KEY = "query-test-key-0123456789abcdef01234"
INGEST_HEADERS = {"X-API-Key": INGEST_KEY}
QUERY_HEADERS = {"X-API-Key": QUERY_KEY}
TEST_DB = "TAMARA_TEST"

TEST_VALUES: dict[str, Any] = {
    "app_env": "test",
    "ingest_api_keys": INGEST_KEY,
    "query_api_keys": QUERY_KEY,
    "mongodb_uri": "mongodb://offline.invalid:27017",
    "mongodb_db": TEST_DB,
    "openai_api_key": "",  # never a real key, even if the shell exports one: tests inject FakeOpenAI
    "vision_concurrency": 1,  # a deterministic vision call order; mongomock is not thread-safe either
}


def make_settings(upload_dir: Path, **overrides: Any) -> Settings:
    """Settings that never read .env."""
    return Settings(_env_file=None, **{**TEST_VALUES, "upload_dir": upload_dir, **overrides})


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
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def multipart_body(fields: dict[str, str], filename: str, content: bytes) -> tuple[bytes, dict[str, str]]:
    """A hand-built multipart body, for file names an HTTP client would escape (NUL, backslash)."""
    boundary = "offline-test-boundary"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n".encode()
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}
