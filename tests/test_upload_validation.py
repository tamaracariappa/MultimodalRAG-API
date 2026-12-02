"""Upload validation (PLAN.md §5.1): every check, its error code, active content (PDF actions,
OOXML macros, XXE, zip-slip), the optional ClamAV scan, and nothing left behind on rejection."""

import io
import socket
import struct

import pytest
from PIL import Image

from app.errors import AppError
from app.validation import uploads
from factories import (
    CORRUPT_PDF,
    OLE2_BYTES,
    ZERO_PAGE_PDF,
    docx_bytes,
    encrypted_pdf_bytes,
    image_bytes,
    make_settings,
    ooxml_variant,
    pdf_bytes,
    pdf_with_open_action,
    pptx_bytes,
    temp_files,
    xlsx_bytes,
    zip_bytes,
)

MIB = 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
XXE = (
    b'<?xml version="1.0"?><!DOCTYPE w [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
    b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">&xxe;</w:document>'
)


@pytest.fixture
def settings(upload_dir):
    return make_settings(upload_dir)


def validate(settings, filename, content):
    return uploads.validate_upload(filename, io.BytesIO(content), settings)


def refused(settings, filename, content, status=400):
    with pytest.raises(AppError) as caught:
        validate(settings, filename, content)
    assert caught.value.status_code == status
    assert temp_files(settings.upload_dir) == []  # nothing left behind
    return caught.value.code


@pytest.mark.parametrize(
    ("filename", "build", "file_type"),
    [
        ("report.pdf", pdf_bytes, "pdf"),
        ("letter.docx", docx_bytes, "docx"),
        ("deck.pptx", pptx_bytes, "pptx"),
        ("sheet.xlsx", xlsx_bytes, "xlsx"),
        ("photo.png", lambda: image_bytes("PNG"), "image"),
        ("photo.jpg", lambda: image_bytes("JPEG"), "image"),
        ("PHOTO.JPEG", lambda: image_bytes("JPEG"), "image"),
        ("photo.webp", lambda: image_bytes("WEBP"), "image"),
        ("goto.pdf", lambda: pdf_with_open_action("[PAGE 0 R/Fit]", link=True), "pdf"),
        ("goto-action.pdf", lambda: pdf_with_open_action("<</S/GoTo/D[PAGE 0 R/Fit]>>"), "pdf"),
        ("notes.txt", lambda: "Café notes\r\nline two\x0c\n".encode(), "txt"),
        ("latin-1.TXT", lambda: "Café".encode("latin-1"), "txt"),
        ("bmi.csv", lambda: b"BMI,Weight\n22.5,70\n", "csv"),  # "BM" would read as a bitmap's magic bytes
        ("bom.csv", lambda: b"\xef\xbb\xbfName,Age\nAda,36\n", "csv"),
    ],
)
def test_allowlisted_and_benign_files_are_accepted(settings, filename, build, file_type):
    content = build()
    upload = validate(settings, filename, content)
    assert (upload.filename, upload.file_type, upload.size_bytes) == (filename, file_type, len(content))
    assert upload.path.read_bytes() == content and upload.path.parent == settings.upload_dir / ".tmp"


REJECTED = [
    # filename, content, code, setting overrides
    ("legacy.doc", OLE2_BYTES, "legacy_office_format", {}),
    ("legacy.ppt", OLE2_BYTES, "legacy_office_format", {}),
    ("legacy.xls", OLE2_BYTES, "legacy_office_format", {}),
    ("notes.md", b"plain text", "unsupported_file_type", {}),
    ("bundle.zip", zip_bytes({"a.txt": b"x"}), "unsupported_file_type", {}),
    ("png-named.txt", image_bytes("PNG"), "content_type_mismatch", {}),
    ("utf-16.csv", "a,b\n".encode("utf-16"), "content_type_mismatch", {}),
    ("nul-after-the-head.txt", b"x" * 9000 + b"\x00", "content_type_mismatch", {}),
    ("ole2-named.txt", OLE2_BYTES, "legacy_office_format", {}),
    ("empty.csv", b"", "empty_file", {}),
    ("README", b"plain text", "unsupported_file_type", {}),
    ("ole2-named.docx", OLE2_BYTES, "legacy_office_format", {}),
    ("text-named.pdf", b"plain text renamed", "content_type_mismatch", {}),
    ("png-named.jpg", image_bytes("PNG"), "content_type_mismatch", {}),
    ("zip-named.docx", zip_bytes({"a.txt": b"x"}), "content_type_mismatch", {}),
    ("xlsx-named.docx", xlsx_bytes(), "content_type_mismatch", {}),
    ("many-parts.docx", zip_bytes({f"part{i}.xml": b"" for i in range(10_001)}), "archive_too_large", {}),
    ("expands.docx", zip_bytes({"big.xml": bytes(2 * MIB)}), "archive_too_large", {"max_ooxml_uncompressed_mb": 1}),
    ("truncated.docx", b"PK\x03\x04" + bytes(64), "corrupt_file", {}),
    ("locked.pdf", encrypted_pdf_bytes(), "encrypted_pdf", {}),
    ("zero-pages.pdf", ZERO_PAGE_PDF, "corrupt_file", {}),
    ("corrupt.pdf", CORRUPT_PDF, "corrupt_file", {}),
    ("long.pdf", pdf_bytes(pages=3), "too_many_pages", {"max_pdf_pages": 2}),
    ("broken.png", PNG_SIGNATURE + bytes(64), "corrupt_file", {}),
    ("empty.pdf", b"", "empty_file", {}),
    ("big.pdf", bytes(2_000_000), "file_too_large", {"max_upload_mb": 1}),
]


@pytest.mark.parametrize(("filename", "content", "code", "overrides"), REJECTED, ids=[case[0] for case in REJECTED])
def test_every_rejection_is_400_with_its_code(upload_dir, filename, content, code, overrides):
    assert refused(make_settings(upload_dir, **overrides), filename, content) == code


# --- active content ---


@pytest.mark.parametrize(
    "action",
    [
        "<</S/JavaScript/JS(app.alert(1))>>",
        "<</S/Java#53cript/JS(app.alert(1))>>",
        "<</S/Launch/F(calc.exe)>>",
        "<</S/SubmitForm/F<</FS/URL/F(https://evil.example)>>>>",
    ],
    ids=["javascript", "escaped-javascript", "launch", "submit-form"],
)
def test_pdfs_with_script_launch_or_submit_actions_are_malicious(settings, action):
    assert refused(settings, "active.pdf", pdf_with_open_action(action)) == "malicious_file"


@pytest.mark.parametrize(
    "parts",
    [
        {"word__vbaProject.bin": b"\xd0\xcf\x11\xe0 vba"},
        {"word__vbaProjectSignature.bin": b"signature"},
        {"xl__macrosheets__sheet1.xml": b"<xm:macrosheet/>"},
        {"[Content_Types].xml": b'<Types><Default ContentType="application/vnd.ms-office.vbaProject" Extension="bin"/></Types>'},
    ],
    ids=["vba-project", "vba-signature", "excel4-macrosheet", "macro-content-type"],
)
def test_office_files_with_macros_are_malicious(settings, parts):
    assert refused(settings, "macro.docx", ooxml_variant(docx_bytes(), **parts)) == "malicious_file"


def test_xxe_in_the_main_part_is_malicious(settings):
    content = ooxml_variant(docx_bytes(), **{"word__document.xml": XXE})
    assert refused(settings, "xxe.docx", content) == "malicious_file"


@pytest.mark.parametrize(
    "xml",
    [XXE.replace(b"<!DOCTYPE", b"<!doctype"), XXE.decode().encode("utf-16"), b"<?xml version='1.0'?><!ENTITY x 'y'><a/>"],
    ids=["lower-case", "utf-16", "bare-entity"],
)
def test_dtd_markers_are_found_in_any_xml_part_and_encoding(settings, xml):
    content = ooxml_variant(docx_bytes(), **{"word__settings.xml": xml})
    assert refused(settings, "xxe.docx", content) == "malicious_file"


def test_a_marker_split_across_read_chunks_is_still_found(settings):
    padding = b"<!--" + b"x" * (MIB - len("<!--") - 4) + b"-->"  # puts <!DOCTYPE across the 1 MiB boundary
    content = ooxml_variant(docx_bytes(), **{"word__styles.xml": padding + b"<!DOCTYPE x><x/>"})
    assert refused(settings, "split.docx", content) == "malicious_file"


@pytest.mark.parametrize("name", ["../evil.txt", "/etc/evil.txt", "C:/evil.txt", "word\\..\\..\\evil.txt"])
def test_zip_slip_part_names_are_malicious(settings, name):
    assert refused(settings, "slip.docx", ooxml_variant(docx_bytes(), **{name: b"x"})) == "malicious_file"


@pytest.mark.parametrize("name", ["word/document.xml", "a/b/c.png", "[Content_Types].xml"])
def test_ordinary_part_names_are_safe(name):
    assert uploads.unsafe_member(name) is False


# --- ClamAV ---


class FakeClamd:
    """A clamd socket: records what is sent and answers `reply` (NUL-terminated, in two recv calls)."""

    def __init__(self, reply):
        self.replies = [reply[:3], reply[3:], b""]
        self.sent = bytearray()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def sendall(self, data):
        self.sent += data

    def recv(self, _size):
        return self.replies.pop(0)


@pytest.fixture
def clamd(monkeypatch, upload_dir):
    """Settings with CLAMAV_HOST set and socket.create_connection answered by `clamd["reply"]`."""
    state = {"reply": b"stream: OK\0", "address": None, "sockets": []}

    def connect(address, timeout):
        state["address"], state["timeout"] = address, timeout
        if isinstance(state["reply"], Exception):
            raise state["reply"]
        state["sockets"].append(FakeClamd(state["reply"]))
        return state["sockets"][-1]

    monkeypatch.setattr(socket, "create_connection", connect)
    state["settings"] = make_settings(upload_dir, clamav_host="clamd.local", clamav_port=3311, clamav_timeout_s=5)
    return state


def test_a_clean_scan_streams_the_file_with_instream_framing(clamd):
    content = pdf_bytes()
    upload = validate(clamd["settings"], "report.pdf", content)
    assert upload.size_bytes == len(content)
    assert (clamd["address"], clamd["timeout"]) == (("clamd.local", 3311), 5)
    [sock] = clamd["sockets"]
    assert bytes(sock.sent) == b"zINSTREAM\0" + struct.pack("!I", len(content)) + content + struct.pack("!I", 0)


def test_a_reply_cut_off_before_its_nul_still_counts(clamd):
    clamd["reply"] = b"stream: OK"  # clamd closed the connection without the terminator
    assert validate(clamd["settings"], "report.pdf", pdf_bytes()).file_type == "pdf"


def test_a_signature_hit_is_400_malware_detected(clamd):
    clamd["reply"] = b"stream: Eicar-Test-Signature FOUND\0"
    assert refused(clamd["settings"], "report.pdf", pdf_bytes()) == "malware_detected"


@pytest.mark.parametrize(
    "reply",
    [ConnectionRefusedError("refused"), TimeoutError("timed out"), b"INSTREAM size limit exceeded. ERROR\0"],
    ids=["unreachable", "timeout", "error-reply"],
)
def test_a_scanner_that_is_configured_but_failing_is_500(clamd, reply):
    clamd["reply"] = reply
    assert refused(clamd["settings"], "report.pdf", pdf_bytes(), status=500) == "malware_scan_failed"


def test_without_clamav_host_nothing_is_scanned(settings, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("no scanner is configured")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    assert validate(settings, "report.pdf", pdf_bytes()).file_type == "pdf"


def test_the_scan_runs_before_any_parser(clamd, monkeypatch):
    clamd["reply"] = b"stream: Win.Exploit FOUND\0"

    def parser(*_args, **_kwargs):
        raise AssertionError("parsed before the scan")

    monkeypatch.setattr(uploads, "_check_structure", parser)
    assert refused(clamd["settings"], "report.pdf", pdf_bytes()) == "malware_detected"


# --- file names, images ---


@pytest.mark.parametrize("name", [None, "", ".", "..", "a..b.pdf", "tab\t.pdf", "del\x7f.pdf", "a/b.pdf", "a\\b.pdf"])
def test_check_filename_rejects(name):
    with pytest.raises(AppError) as excinfo:
        uploads.check_filename(name)
    assert (excinfo.value.status_code, excinfo.value.code) == (400, "unsafe_filename")


def test_check_filename_keeps_ordinary_names():
    assert uploads.check_filename("Q2 report (final) é.pdf") == "Q2 report (final) é.pdf"


def test_decompression_bomb_is_rejected(settings, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # a 20x20 image is then over twice the limit
    assert refused(settings, "bomb.png", image_bytes("PNG", size=(20, 20))) == "image_too_large"


def test_image_decoder_must_agree_with_the_extension(tmp_path):
    # Defence in depth behind the magic-byte check, which already rejects renamed images.
    path = tmp_path / "upload"
    path.write_bytes(image_bytes("JPEG"))
    with pytest.raises(AppError) as excinfo:
        uploads._check_image(path, "PNG")
    assert excinfo.value.code == "content_type_mismatch"
