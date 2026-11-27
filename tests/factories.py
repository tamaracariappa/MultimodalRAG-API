"""In-memory test data (PLAN.md §6.0): settings, credentials and every test document.

No binary fixtures are committed; spoofed files are made by renaming bytes.
"""

import io
import zipfile
from pathlib import Path
from typing import Any

import docx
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
