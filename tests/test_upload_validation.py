"""PLAN.md §5.1 validation matrix: every check, its error code, and nothing left behind on rejection."""

import pytest
from PIL import Image

from app.errors import AppError
from app.validation import uploads
from factories import (
    CORRUPT_PDF,
    INGEST_HEADERS,
    OLE2_BYTES,
    ZERO_PAGE_PDF,
    docx_bytes,
    encrypted_pdf_bytes,
    image_bytes,
    multipart_body,
    pdf_bytes,
    pptx_bytes,
    xlsx_bytes,
    zip_bytes,
)

INGEST_URL = "/api/v1/documents/ingest"
MIB = 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def post_file(client, filename, content, **fields):
    data = {"project_id": "demo", **fields}
    return client.post(INGEST_URL, headers=INGEST_HEADERS, data=data, files={"file": (filename, content)})


def assert_nothing_stored(upload_dir, db):
    assert [path for path in upload_dir.rglob("*") if path.is_file()] == []
    assert db.sources.count_documents({}) == 0
    assert db.jobs.count_documents({}) == 0


@pytest.mark.parametrize(
    ("filename", "build"),
    [
        ("report.pdf", pdf_bytes),
        ("letter.docx", docx_bytes),
        ("deck.pptx", pptx_bytes),
        ("sheet.xlsx", xlsx_bytes),
        ("photo.png", lambda: image_bytes("PNG")),
        ("photo.jpg", lambda: image_bytes("JPEG")),
        ("PHOTO.JPEG", lambda: image_bytes("JPEG")),
        ("photo.webp", lambda: image_bytes("WEBP")),
    ],
)
def test_allowlisted_types_are_accepted(client, filename, build):
    response = post_file(client, filename, build())
    assert response.status_code == 202, response.text


REJECTED = [
    # filename, content, status, code, setting overrides
    ("legacy.doc", OLE2_BYTES, 415, "legacy_office_format", {}),
    ("legacy.ppt", OLE2_BYTES, 415, "legacy_office_format", {}),
    ("legacy.xls", OLE2_BYTES, 415, "legacy_office_format", {}),
    ("notes.txt", b"plain text", 415, "unsupported_file_type", {}),
    ("bundle.zip", zip_bytes({"a.txt": b"x"}), 415, "unsupported_file_type", {}),
    ("README", b"plain text", 415, "unsupported_file_type", {}),
    ("ole2-named.docx", OLE2_BYTES, 415, "legacy_office_format", {}),
    ("text-named.pdf", b"plain text renamed", 415, "content_type_mismatch", {}),
    ("png-named.jpg", image_bytes("PNG"), 415, "content_type_mismatch", {}),
    ("zip-named.docx", zip_bytes({"a.txt": b"x"}), 415, "content_type_mismatch", {}),
    ("xlsx-named.docx", xlsx_bytes(), 415, "content_type_mismatch", {}),
    ("many-parts.docx", zip_bytes({f"part{i}.xml": b"" for i in range(10_001)}), 400, "archive_too_large", {}),
    ("expands.docx", zip_bytes({"big.xml": bytes(2 * MIB)}), 400, "archive_too_large", {"max_ooxml_uncompressed_mb": 1}),
    ("truncated.docx", b"PK\x03\x04" + bytes(64), 400, "corrupt_file", {}),
    ("locked.pdf", encrypted_pdf_bytes(), 400, "encrypted_pdf", {}),
    ("zero-pages.pdf", ZERO_PAGE_PDF, 400, "corrupt_file", {}),
    ("corrupt.pdf", CORRUPT_PDF, 400, "corrupt_file", {}),
    ("long.pdf", pdf_bytes(pages=3), 400, "too_many_pages", {"max_pdf_pages": 2}),
    ("broken.png", PNG_SIGNATURE + bytes(64), 400, "corrupt_file", {}),
    ("empty.pdf", b"", 400, "empty_file", {}),
    ("big.pdf", bytes(2_000_000), 413, "file_too_large", {"max_upload_mb": 1}),
]


@pytest.mark.parametrize(
    ("filename", "content", "status", "code", "overrides"), REJECTED, ids=[case[0] for case in REJECTED]
)
def test_rejected_upload_leaves_nothing_behind(make_client, upload_dir, db, filename, content, status, code, overrides):
    response = post_file(make_client(**overrides), filename, content)
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
    assert_nothing_stored(upload_dir, db)


@pytest.mark.parametrize(
    "filename",
    ["../a.pdf", "a/b.pdf", "a\\b.pdf", "a\x00.pdf", "x" * 252 + ".pdf"],
    ids=["parent-dir", "slash", "backslash", "nul", "256-chars"],
)
def test_unsafe_filenames_are_rejected(client, upload_dir, db, filename):
    body, headers = multipart_body({"project_id": "demo"}, filename, pdf_bytes())
    response = client.post(INGEST_URL, content=body, headers={**INGEST_HEADERS, **headers})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unsafe_filename"
    assert_nothing_stored(upload_dir, db)


@pytest.mark.parametrize("name", [None, "", ".", "..", "a..b.pdf", "tab\t.pdf", "del\x7f.pdf"])
def test_check_filename_rejects(name):
    with pytest.raises(AppError) as excinfo:
        uploads.check_filename(name)
    assert excinfo.value.code == "unsafe_filename"


def test_check_filename_keeps_ordinary_names():
    assert uploads.check_filename("Q2 report (final) é.pdf") == "Q2 report (final) é.pdf"


@pytest.mark.parametrize(
    "fields", [{}, {"project_id": "bad id!"}, {"project_id": "p" * 65}], ids=["missing", "bad-chars", "too-long"]
)
def test_form_fields_are_validated(client, upload_dir, db, fields):
    response = client.post(INGEST_URL, headers=INGEST_HEADERS, data=fields, files={"file": ("report.pdf", pdf_bytes())})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["field"] == "project_id"
    assert_nothing_stored(upload_dir, db)


def test_declared_oversized_body_is_refused_before_parsing(make_client, upload_dir, db):
    response = post_file(make_client(max_upload_mb=1), "big.pdf", bytes(3 * MIB))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.headers["X-Request-ID"] == response.json()["error"]["request_id"]
    assert_nothing_stored(upload_dir, db)


def test_streamed_oversized_body_is_cut_off(make_client, upload_dir, db):
    client = make_client(max_upload_mb=1)
    body, headers = multipart_body({"project_id": "demo"}, "big.pdf", bytes(3 * MIB))
    # A generator body goes out chunked, without Content-Length: the guard counts bytes instead.
    response = client.post(INGEST_URL, content=(part for part in [body]), headers={**INGEST_HEADERS, **headers})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert_nothing_stored(upload_dir, db)


def test_other_routes_accept_at_most_1_mib(client):
    response = client.request("DELETE", "/api/v1/documents/doc-1", headers=INGEST_HEADERS, content=bytes(MIB + 1))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def test_decompression_bomb_is_rejected(client, upload_dir, db, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # a 20x20 image is then over twice the limit
    response = post_file(client, "bomb.png", image_bytes("PNG", size=(20, 20)))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "image_too_large"
    assert_nothing_stored(upload_dir, db)


def test_image_decoder_must_agree_with_the_extension(tmp_path):
    # Defence in depth behind the magic-byte check, which already rejects renamed images.
    path = tmp_path / "upload"
    path.write_bytes(image_bytes("JPEG"))
    with pytest.raises(AppError) as excinfo:
        uploads._check_image(path, "PNG")
    assert excinfo.value.code == "content_type_mismatch"
