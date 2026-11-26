"""Upload validation, PLAN.md §5.1: ordered checks, first failure wins.

Step 0 (body-size guard) lives in app.main and step 1 (form fields) in the route signature;
this module runs steps 2-6 and leaves a validated temp file for the intake protocol (§3.8 A).
"""

import hashlib
import os
import threading
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import filetype
import pymupdf
from PIL import Image

from app.config import Settings
from app.errors import AppError
from app.storage.document_reader import new_temp_path

# PyMuPDF is not thread-safe: every PyMuPDF call in the process holds this lock.
MUPDF_LOCK = threading.Lock()

MIB = 1024 * 1024
MAX_FILENAME_CHARS = 255
MAX_ZIP_ENTRIES = 10_000
OLE2_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")
LEGACY_SUFFIXES = {".doc", ".ppt", ".xls"}

# suffix -> (file_type, mime_type)
FILE_TYPES = {
    ".pdf": ("pdf", "application/pdf"),
    ".docx": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ".pptx": ("pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    ".xlsx": ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".webp": ("image", "image/webp"),
}
OOXML_MAIN_PART = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}
# OOXML is a ZIP container: magic bytes may read as plain zip or any Office type; step 6 decides.
ZIP_MIMES = {"application/zip", *(FILE_TYPES[suffix][1] for suffix in OOXML_MAIN_PART)}
PIL_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


@dataclass(frozen=True)
class ValidatedUpload:
    path: Path  # temp file under <upload_dir>/.tmp/; the caller moves or deletes it
    filename: str
    suffix: str
    file_type: str
    mime_type: str
    size_bytes: int
    file_hash: str


def validate_upload(filename: str | None, stream: BinaryIO, settings: Settings) -> ValidatedUpload:
    """Run steps 2-6. On any failure the temp file is removed and an AppError raised."""
    name = check_filename(filename)
    suffix = check_extension(name)
    path = new_temp_path(settings.upload_dir)
    try:
        file_hash, size = _copy_to(path, stream, settings.max_upload_mb * MIB)
        _check_magic(path, suffix)
        _check_structure(path, suffix, settings)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    file_type, mime_type = FILE_TYPES[suffix]
    return ValidatedUpload(path, name, suffix, file_type, mime_type, size, file_hash)


def check_filename(filename: str | None) -> str:
    """Step 2. The name is stored as metadata only, but it must still be a plain file name."""
    name = filename or ""
    if (
        not name
        or len(name) > MAX_FILENAME_CHARS
        or any(unicodedata.category(char) == "Cc" for char in name)
        or "/" in name
        or "\\" in name
        or name in (".", "..")
        or ".." in name
        or os.path.basename(name) != name
    ):
        raise AppError(400, "unsafe_filename", "The file name is missing or unsafe.")
    return name


def check_extension(name: str) -> str:
    """Step 3: the lower-cased last suffix must be on the allowlist."""
    suffix = os.path.splitext(name)[1].lower()
    if suffix in LEGACY_SUFFIXES:
        raise _legacy_format()
    if suffix not in FILE_TYPES:
        raise AppError(
            415,
            "unsupported_file_type",
            "Only .pdf, .pptx, .docx, .xlsx, .png, .jpg, .jpeg and .webp files are accepted.",
        )
    return suffix


def _copy_to(path: Path, stream: BinaryIO, max_bytes: int) -> tuple[str, int]:
    """Step 4: copy in 1 MiB chunks while hashing and counting; stop as soon as the cap is passed."""
    digest = hashlib.sha256()
    size = 0
    with path.open("xb") as out:
        while chunk := stream.read(MIB):
            size += len(chunk)
            if size > max_bytes:
                raise AppError(413, "file_too_large", f"The file exceeds the {max_bytes // MIB} MB upload limit.")
            digest.update(chunk)
            out.write(chunk)
    if size == 0:
        raise AppError(400, "empty_file", "The uploaded file is empty.")
    return digest.hexdigest(), size


def _check_magic(path: Path, suffix: str) -> None:
    """Step 5: the leading bytes must agree with the extension."""
    with path.open("rb") as file:
        head = file.read(8192)
    if head.startswith(OLE2_MAGIC):
        raise _legacy_format()
    kind = filetype.guess(head)
    accepted = ZIP_MIMES if suffix in OOXML_MAIN_PART else {FILE_TYPES[suffix][1]}
    if kind is None or kind.mime not in accepted:
        raise _content_mismatch()


def _check_structure(path: Path, suffix: str, settings: Settings) -> None:
    """Step 6: open the file the way the extractors will."""
    if suffix == ".pdf":
        _check_pdf(path, settings.max_pdf_pages)
    elif suffix in OOXML_MAIN_PART:
        _check_ooxml(path, OOXML_MAIN_PART[suffix], settings.max_ooxml_uncompressed_mb * MIB)
    else:
        _check_image(path, PIL_FORMATS[suffix])


def _check_pdf(path: Path, max_pages: int) -> None:
    try:
        with MUPDF_LOCK, pymupdf.open(path, filetype="pdf") as doc:
            encrypted, pages = doc.needs_pass, doc.page_count
    except RuntimeError:  # pymupdf.FileDataError and its siblings: report as corrupt (0 pages)
        # Deliberately not chained: the MuPDF exception keeps the half-open file alive, and
        # Windows then refuses to delete the temp file while our error propagates.
        encrypted, pages = False, 0
    if encrypted:
        raise AppError(400, "encrypted_pdf", "Password-protected PDFs are not supported.")
    if pages == 0:
        raise _corrupt()
    if pages > max_pages:
        raise AppError(400, "too_many_pages", f"The PDF has {pages} pages; the limit is {max_pages}.")


def _check_ooxml(path: Path, main_part: str, max_uncompressed: int) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise _corrupt() from exc
    if len(entries) > MAX_ZIP_ENTRIES or sum(entry.file_size for entry in entries) > max_uncompressed:
        raise AppError(
            400, "archive_too_large", "The Office file has too many parts or expands beyond the size limit."
        )
    names = {entry.filename for entry in entries}
    if "[Content_Types].xml" not in names or main_part not in names:
        raise _content_mismatch()  # a renamed plain zip, or another Office type


def _check_image(path: Path, expected_format: str) -> None:
    try:
        with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as image:
            detected = image.format
            image.verify()
    except Image.DecompressionBombError as exc:
        raise AppError(400, "image_too_large", "The image exceeds the decoder's pixel limit.") from exc
    except Exception as exc:  # Pillow signals damage with many exception types
        raise _corrupt() from exc
    if detected != expected_format:
        raise _content_mismatch()


def _legacy_format() -> AppError:
    return AppError(
        415,
        "legacy_office_format",
        "Legacy .doc, .ppt and .xls files are not supported; save them as .docx, .pptx or .xlsx.",
    )


def _content_mismatch() -> AppError:
    return AppError(415, "content_type_mismatch", "The file content does not match its extension.")


def _corrupt() -> AppError:
    return AppError(400, "corrupt_file", "The file is damaged and cannot be opened.")
