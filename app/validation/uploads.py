"""File validation (PLAN.md §5.1): ordered checks, first failure wins, every rejection a 400.

validate_url downloads a job's file; validate_upload checks a temp copy: file name, extension,
size, magic bytes, the optional ClamAV scan (before any parser touches the bytes), structure
(pages, archive size, image decoding) and active content (PDF actions, OOXML macros, zip-slip
names, XML DTDs).
"""

import hashlib
import logging
import os
import re
import socket
import struct
import threading
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import filetype
import pymupdf
from PIL import Image

from app.config import Settings
from app.errors import AppError
from app.storage.document_reader import fetch_public_url, new_temp_path

logger = logging.getLogger(__name__)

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
    ".txt": ("txt", "text/plain"),
    ".csv": ("csv", "text/csv"),
}
TEXT_SUFFIXES = {".txt", ".csv"}  # no magic bytes: text is told by having no NUL byte
OOXML_MAIN_PART = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}
# OOXML is a ZIP container: magic bytes may read as plain zip or any Office type; step 6 decides.
ZIP_MIMES = {"application/zip", *(FILE_TYPES[suffix][1] for suffix in OOXML_MAIN_PART)}
PIL_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}

# Actions that run script, launch a program or send form data out, matched in MuPDF's canonical
# serialisation of every object, so #-escaped names (/Java#53cript) are caught too. Benign
# actions (GoTo, URI, Named, an /OpenAction that only opens a page) never match.
PDF_ACTIVE = re.compile(r"/S\s*/(?:JavaScript|Launch|SubmitForm)\b|/JS\b")
# DTD declarations (XXE, entity expansion), lower-cased, in every encoding XML parts may use.
XML_MARKERS = tuple(
    marker.encode(codec) for marker in ("<!doctype", "<!entity") for codec in ("utf-8", "utf-16-le", "utf-16-be")
)
CLAMAV_CHUNK = 64 * 1024


@dataclass(frozen=True)
class ValidatedUpload:
    path: Path  # temp file under <upload_dir>/.tmp/; the caller deletes it
    filename: str
    suffix: str
    file_type: str
    mime_type: str
    size_bytes: int
    file_hash: str


def validate_upload(filename: str | None, stream: BinaryIO, settings: Settings) -> ValidatedUpload:
    """Run steps 2-7. On any failure the temp file is removed and an AppError raised."""
    name = check_filename(filename)
    suffix = check_extension(name)
    path = new_temp_path(settings.upload_dir)
    try:
        file_hash, size = _copy_to(path, stream, settings.max_upload_mb * MIB)
        _check_magic(path, suffix)
        scan_for_malware(path, settings)
        _check_structure(path, suffix, settings)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    file_type, mime_type = FILE_TYPES[suffix]
    return ValidatedUpload(path, name, suffix, file_type, mime_type, size, file_hash)


def validate_url(url: str, settings: Settings, *, http_client: Any = None) -> ValidatedUpload:
    """Download a public HTTPS file (document_reader.fetch_public_url) and validate it like an
    upload; the download is always removed, the validated copy is the caller's to delete."""
    path, filename = fetch_public_url(url, settings.upload_dir, settings, http_client=http_client)
    try:
        with path.open("rb") as stream:
            return validate_upload(filename, stream, settings)
    finally:
        path.unlink(missing_ok=True)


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
            400,
            "unsupported_file_type",
            "Only .pdf, .pptx, .docx, .xlsx, .png, .jpg, .jpeg, .webp, .txt and .csv files are accepted.",
        )
    return suffix


def unsafe_member(name: str) -> bool:
    """A zip member name that could escape an extraction directory (zip-slip): empty, absolute,
    with a backslash or a drive prefix, or with a `..` part."""
    return not name or name.startswith("/") or "\\" in name or ":" in name or ".." in name.split("/")


def scan_for_malware(path: Path, settings: Settings) -> None:
    """Step 5b, a no-op unless CLAMAV_HOST is set: stream the file to clamd (zINSTREAM). A
    signature hit is 400 malware_detected; clamd unreachable, timing out or answering anything
    else is 500 malware_scan_failed (clamd's StreamMaxLength must cover MAX_UPLOAD_MB)."""
    if not settings.clamav_host:
        return
    try:
        address = (settings.clamav_host, settings.clamav_port)
        with socket.create_connection(address, timeout=settings.clamav_timeout_s) as sock, path.open("rb") as file:
            sock.sendall(b"zINSTREAM\0")
            while chunk := file.read(CLAMAV_CHUNK):
                sock.sendall(struct.pack("!I", len(chunk)) + chunk)
            sock.sendall(struct.pack("!I", 0))
            reply = _clamd_reply(sock)
    except OSError as exc:
        logger.error("ClamAV scan failed: %s", type(exc).__name__)
        raise _scan_failed() from exc
    if reply.endswith(b"FOUND"):
        logger.warning("ClamAV rejected an upload: %s", reply.decode(errors="replace"))
        raise AppError(400, "malware_detected", "The file was rejected by the malware scanner.")
    if not reply.endswith(b"OK"):
        logger.error("ClamAV answered: %s", reply.decode(errors="replace"))
        raise _scan_failed()


def _clamd_reply(sock: socket.socket) -> bytes:
    """clamd's NUL-terminated answer, e.g. b"stream: OK" or b"stream: Eicar-Signature FOUND"."""
    reply = b""
    while not reply.endswith(b"\0"):
        data = sock.recv(4096)
        if not data:
            break
        reply += data
    return reply.rstrip(b"\0").strip()


def _copy_to(path: Path, stream: BinaryIO, max_bytes: int) -> tuple[str, int]:
    """Step 4: copy in 1 MiB chunks while hashing and counting; stop as soon as the cap is passed."""
    digest = hashlib.sha256()
    size = 0
    with path.open("xb") as out:
        while chunk := stream.read(MIB):
            size += len(chunk)
            if size > max_bytes:
                raise AppError(400, "file_too_large", f"The file exceeds the {max_bytes // MIB} MB upload limit.")
            digest.update(chunk)
            out.write(chunk)
    if size == 0:
        raise AppError(400, "empty_file", "The uploaded file is empty.")
    return digest.hexdigest(), size


def _check_magic(path: Path, suffix: str) -> None:
    """Step 5: the leading bytes must agree with the extension. Text has no magic bytes: a .txt or
    .csv must hold no NUL byte anywhere, which every binary format (and UTF-16) does early on."""
    with path.open("rb") as file:
        head = file.read(8192)
        if head.startswith(OLE2_MAGIC):
            raise _legacy_format()
        if suffix in TEXT_SUFFIXES:
            if b"\0" in head or any(b"\0" in chunk for chunk in iter(lambda: file.read(MIB), b"")):
                raise _content_mismatch()
            return
    kind = filetype.guess(head)
    accepted = ZIP_MIMES if suffix in OOXML_MAIN_PART else {FILE_TYPES[suffix][1]}
    if kind is None or kind.mime not in accepted:
        raise _content_mismatch()


def _check_structure(path: Path, suffix: str, settings: Settings) -> None:
    """Steps 6-7: open the file the way the extractors will, then look for active content. Text
    has neither: its extractor decodes it."""
    if suffix == ".pdf":
        _check_pdf(path, settings.max_pdf_pages)
    elif suffix in OOXML_MAIN_PART:
        _check_ooxml(path, OOXML_MAIN_PART[suffix], settings.max_ooxml_uncompressed_mb * MIB)
    elif suffix in PIL_FORMATS:
        _check_image(path, PIL_FORMATS[suffix])


def _check_pdf(path: Path, max_pages: int) -> None:
    try:
        with MUPDF_LOCK, pymupdf.open(path, filetype="pdf") as doc:
            encrypted, pages = doc.needs_pass, doc.page_count
            active = not encrypted and 0 < pages <= max_pages and _pdf_has_active_content(doc)
    except Exception:  # fail closed: whatever MuPDF cannot open or walk is reported as corrupt
        # Deliberately not chained: the MuPDF exception keeps the half-open file alive, and
        # Windows then refuses to delete the temp file while our error propagates.
        encrypted, pages, active = False, 0, False
    if encrypted:
        raise AppError(400, "encrypted_pdf", "Password-protected PDFs are not supported.")
    if pages == 0:
        raise _corrupt()
    if pages > max_pages:
        raise AppError(400, "too_many_pages", f"The PDF has {pages} pages; the limit is {max_pages}.")
    if active:
        raise _malicious("The PDF contains JavaScript, launch or form-submit actions.")


def _pdf_has_active_content(doc: Any) -> bool:
    """True when any object holds a JavaScript, launch or form-submit action, or a /JS script.
    Stream data is never read: xref_object returns an object's dictionary only."""
    return any(PDF_ACTIVE.search(doc.xref_object(xref, compressed=True)) for xref in range(1, doc.xref_length()))


def _check_ooxml(path: Path, main_part: str, max_uncompressed: int) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ZIP_ENTRIES or sum(entry.file_size for entry in entries) > max_uncompressed:
                raise AppError(
                    400, "archive_too_large", "The Office file has too many parts or expands beyond the size limit."
                )
            names = {entry.filename for entry in entries}
            if "[Content_Types].xml" not in names or main_part not in names:
                raise _content_mismatch()  # a renamed plain zip, or another Office type
            threat = _ooxml_threat(archive, entries)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
        raise _corrupt() from exc
    if threat:
        raise _malicious(threat)


def _ooxml_threat(archive: zipfile.ZipFile, entries: list[zipfile.ZipInfo]) -> str | None:
    """Why an Office package is refused, or None: zip-slip names, VBA or Excel 4 macro parts, or
    a DTD in any XML part. Declared sizes bound every read (checked by the caller)."""
    for entry in entries:
        name = entry.filename.lower()
        if unsafe_member(entry.filename):
            return "The Office file contains an unsafe part name."
        base = name.rsplit("/", 1)[-1]
        if (base.startswith("vba") and base.endswith(".bin")) or "/macrosheets/" in f"/{name}":
            return "The Office file contains macros."
    content_types = archive.read("[Content_Types].xml").lower()
    if b"vbaproject" in content_types or b"macroenabled" in content_types:
        return "The Office file contains macros."
    for entry in entries:
        if entry.filename.lower().endswith((".xml", ".rels")) and _declares_dtd(archive, entry):
            return "The Office file declares an XML DTD or entities."
    return None


def _declares_dtd(archive: zipfile.ZipFile, entry: zipfile.ZipInfo) -> bool:
    """Stream one XML part looking for <!DOCTYPE or <!ENTITY, across chunk boundaries."""
    keep = max(map(len, XML_MARKERS)) - 1
    tail = b""
    with archive.open(entry) as member:
        while chunk := member.read(MIB):
            window = tail + chunk.lower()
            if any(marker in window for marker in XML_MARKERS):
                return True
            tail = window[-keep:]
    return False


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
        400,
        "legacy_office_format",
        "Legacy .doc, .ppt and .xls files are not supported; save them as .docx, .pptx or .xlsx.",
    )


def _content_mismatch() -> AppError:
    return AppError(400, "content_type_mismatch", "The file content does not match its extension.")


def _corrupt() -> AppError:
    return AppError(400, "corrupt_file", "The file is damaged and cannot be opened.")


def _malicious(message: str) -> AppError:
    return AppError(400, "malicious_file", message)


def _scan_failed() -> AppError:
    return AppError(500, "malware_scan_failed", "The malware scanner is unavailable; retry later.")
