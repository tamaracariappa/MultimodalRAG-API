"""The HTTP contract: 200, 201, 400 (FastAPI validation included), 404, 409 and 500, through the
real app on mongomock with FakeOpenAI and httpx.MockTransport. Nothing leaves the machine."""

import logging

import httpx
import openai
import pymupdf
import pytest
from bson import ObjectId
from pymongo.errors import ServerSelectionTimeoutError

from app.rag import partner_pipeline
from app.storage.partner_store import PartnerTenantStore
from factories import (
    DOC_ID,
    INGEST_HEADERS,
    OTHER_DOC_ID,
    S3_HOST,
    TEST_DB,
    deck_pptx_bytes,
    document_status,
    gallery_pdf_bytes,
    multipart_body,
    pdf_bytes,
    pdf_with_open_action,
    report_pdf_bytes,
    seed_document,
    temp_files,
)
from fake_openai import embed_inputs, status_error, text_response

INGEST, INGEST_URL = "/api/v1/documents/ingest", "/api/v1/documents/ingest-url"
DOC_URL = f"/api/v1/documents/{DOC_ID}"
REPORT = report_pdf_bytes()
ROW_KEYS = ["_id", "documentId", "chunkNumber", "chunkData", "chunkEmbedding", "__v", "createdAt", "updatedAt"]
FILE_URL = f"https://bucket.{S3_HOST}/reports/Q3%20report.pdf?X-Amz-Signature=secret"


def upload(client, content=REPORT, *, filename="report.pdf", headers=None, **fields):
    data = {"document_id": DOC_ID, **fields}
    return client.post(INGEST, headers={**INGEST_HEADERS, **(headers or {})}, data=data, files={"file": (filename, content)})


def rows(mongo, document_id=DOC_ID, db=TEST_DB):
    return list(mongo[db].document_vector_embeddings.find({"documentId": document_id}).sort("chunkNumber", 1))


def report_calls(fake_openai, *summaries):
    """One vision call per uncached figure of REPORT, then one embeddings batch."""
    fake_openai.results = [text_response(summary) for summary in summaries] + [embed_inputs]


@pytest.fixture
def s3(monkeypatch):
    """Every httpx.Client the app makes talks to a MockTransport serving `s3.content`."""
    real_client = httpx.Client
    server = type("S3", (), {"content": REPORT, "status": 200, "requests": []})()

    def handler(request):
        server.requests.append(request.method)
        if request.method == "HEAD":
            return httpx.Response(405)
        return httpx.Response(server.status, content=server.content if server.status == 200 else b"")

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    return server


# --- 201 ---


def test_an_upload_is_embedded_into_document_vector_embeddings(client, mongo, fake_openai, upload_dir):
    seed_document(mongo)
    report_calls(fake_openai, "A gray checkerboard.", "Four blue bars.")
    response = upload(client, headers={"X-Client-Tag": "pytest", "X-Request-ID": "req-ingest-1"})

    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["document_id"], body["tenant_id"], body["chunks_created"], body["warnings"]) == (DOC_ID, "TAMARA", 5, [])
    assert body["counts"] == {
        "units": 2,
        "chunks": 5,
        "by_type": {"text": 2, "table": 1, "figure": 2},
        "figures": {"candidates": 3, "skipped": 1, "summarized": 2, "cached": 0, "pending": 0, "failed": 0},
        "ocr": {"detected": 0, "transcribed": 0, "cached": 0, "skipped_cap": 0, "failed": 0},
    }
    assert body["skips"]["by_reason"] == {"inside_table_or_image": 1}
    assert (body["usage"]["calls"], set(body["usage"]["by_operation"])) == (3, {"embedding", "vision_summary"})
    assert body["usage"]["estimated_cost_usd"] > 0

    stored = rows(mongo)
    assert [list(row) for row in stored] == [ROW_KEYS] * 5
    assert [row["chunkNumber"] for row in stored] == [0, 1, 2, 3, 4]
    assert all(len(row["chunkEmbedding"]) == 1536 for row in stored)
    assert stored[0]["chunkData"].startswith("report.pdf | page 1\n")
    assert document_status(mongo) == {"embeddingStatus": "done", "documentParsedStatus": True}
    ledger = list(mongo[TEST_DB].api_usage.find())
    assert sorted(row["operation"] for row in ledger) == ["embedding", "vision_summary", "vision_summary"]
    assert {(row["project_id"], row["source_id"], row["request_id"], row["client_tag"]) for row in ledger} == {
        ("TAMARA", DOC_ID, "req-ingest-1", "pytest")
    }
    assert mongo[TEST_DB].figure_summaries.count_documents({"_id": {"$regex": "^TAMARA:"}}) == 2
    assert temp_files(upload_dir) == []


def test_a_url_is_downloaded_validated_and_embedded(make_client, mongo, fake_openai, upload_dir, s3):
    client = make_client(s3_allowed_hosts=S3_HOST)
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    response = client.post(
        INGEST_URL, headers=INGEST_HEADERS, json={"url": FILE_URL, "document_id": DOC_ID, "max_vision_calls": 0}
    )
    assert response.status_code == 201, response.text
    assert response.json()["chunks_created"] == 5
    assert s3.requests == ["HEAD", "GET"]
    assert len(rows(mongo)) == 5
    assert temp_files(upload_dir) == []  # the download and the validated copy are both gone


def test_an_office_file_goes_through_the_same_path(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    response = upload(client, deck_pptx_bytes(), filename="deck.pptx", max_vision_calls="0")
    assert response.status_code == 201, response.text
    assert response.json()["counts"]["by_type"] == {"text": 1, "table": 1, "figure": 1}
    assert [row["chunkData"].split("\n")[0] for row in rows(mongo)] == [
        "deck.pptx | slide 1",
        "Table (slide 1): Revenue overview",
        "Figure (slide 1): Caption: Revenue overview Revenue grew in Europe. Speaker notes: Mention the EU.",
    ]


# --- 409 and force ---


def test_existing_rows_are_409_until_force_replaces_them(client, mongo, fake_openai):
    seed_document(mongo)
    report_calls(fake_openai, "One.", "Two.")
    assert upload(client).status_code == 201
    first_ids = [row["_id"] for row in rows(mongo)]
    calls = len(fake_openai.calls)

    again = upload(client)
    assert (again.status_code, again.json()["error"]["code"]) == (409, "document_exists")
    assert len(fake_openai.calls) == calls

    fake_openai.results = [embed_inputs]  # both figures come from the tenant's cache now
    forced = upload(client, force="true")
    assert forced.status_code == 201, forced.text
    assert forced.json()["counts"]["figures"]["cached"] == 2
    assert [endpoint for endpoint, _ in fake_openai.calls[calls:]] == ["embeddings.create"]
    replaced = rows(mongo)
    assert len(replaced) == 5 and not {row["_id"] for row in replaced} & set(first_ids)


@pytest.mark.parametrize("force", ["false", "true"])
def test_a_document_being_processed_is_409(client, mongo, fake_openai, upload_dir, force):
    seed_document(mongo, embeddingStatus="processing")
    response = upload(client, force=force)
    assert (response.status_code, response.json()["error"]["code"]) == (409, "document_processing")
    assert fake_openai.calls == [] and temp_files(upload_dir) == []
    assert document_status(mongo) == {"embeddingStatus": "processing"}


# --- 404 ---


@pytest.mark.parametrize("existing", [None, {"isDeleted": True}], ids=["missing", "deleted"])
def test_an_unknown_or_deleted_document_is_404(client, mongo, fake_openai, existing):
    if existing:
        seed_document(mongo, **existing)
    response = upload(client)
    assert (response.status_code, response.json()["error"]["code"]) == (404, "document_not_found")
    assert fake_openai.calls == []


# --- 400 ---


@pytest.mark.parametrize(
    ("fields", "field"),
    [
        ({"document_id": None}, "document_id"),
        ({"document_id": "not-an-object-id"}, "document_id"),
        ({"tenant_id": "bad tenant!"}, "tenant_id"),
        ({"force": "maybe"}, "force"),
        ({"max_vision_calls": "-1"}, "max_vision_calls"),
    ],
    ids=["missing-id", "malformed-id", "tenant", "force", "negative-cap"],
)
def test_invalid_form_fields_are_400_not_422(client, mongo, fake_openai, upload_dir, fields, field):
    seed_document(mongo)
    data = {name: value for name, value in ({"document_id": DOC_ID} | fields).items() if value is not None}
    response = client.post(INGEST, headers=INGEST_HEADERS, data=data, files={"file": ("report.pdf", REPORT)})
    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["details"][0]["field"]) == ("validation_error", field)
    assert fake_openai.calls == [] and document_status(mongo) == {} and temp_files(upload_dir) == []


def test_a_missing_file_is_400(client):
    response = client.post(INGEST, headers=INGEST_HEADERS, data={"document_id": DOC_ID})
    assert (response.status_code, response.json()["error"]["details"][0]["field"]) == (400, "file")


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"document_id": DOC_ID}, "url"),
        ({"url": "", "document_id": DOC_ID}, "url"),
        ({"url": FILE_URL, "document_id": "123"}, "document_id"),
        ({"url": FILE_URL, "document_id": DOC_ID, "unknown": 1}, "unknown"),
    ],
    ids=["missing-url", "empty-url", "malformed-id", "unknown-field"],
)
def test_invalid_url_bodies_are_400(client, body, field):
    response = client.post(INGEST_URL, headers=INGEST_HEADERS, json=body)
    assert (response.status_code, response.json()["error"]["details"][0]["field"]) == (400, field)


def test_malformed_json_is_400(client):
    response = client.post(INGEST_URL, headers={**INGEST_HEADERS, "Content-Type": "application/json"}, content=b"{not json")
    assert (response.status_code, response.json()["error"]["code"]) == (400, "validation_error")


@pytest.mark.parametrize(
    ("filename", "content", "code"),
    [
        ("notes.txt", b"plain text", "unsupported_file_type"),
        ("renamed.pdf", b"plain text renamed", "content_type_mismatch"),
        ("script.pdf", pdf_with_open_action("<</S/JavaScript/JS(app.alert(1))>>"), "malicious_file"),
        ("empty.pdf", b"", "empty_file"),
    ],
)
def test_a_refused_file_is_400_and_marks_the_document_skipped(client, mongo, fake_openai, upload_dir, filename, content, code):
    seed_document(mongo)
    response = upload(client, content, filename=filename)
    assert (response.status_code, response.json()["error"]["code"]) == (400, code)
    assert document_status(mongo) == {"embeddingStatus": "skipped", "documentParsedStatus": False, "embeddingSkipReason": code}
    assert rows(mongo) == [] and fake_openai.calls == [] and temp_files(upload_dir) == []


def test_a_file_with_nothing_to_extract_is_400(client, mongo, fake_openai):
    seed_document(mongo)
    with pymupdf.open() as document:
        document.new_page()
        blank = document.tobytes()
    response = upload(client, blank, filename="blank.pdf")
    assert (response.status_code, response.json()["error"]["code"]) == (400, "empty_extraction")
    assert document_status(mongo)["embeddingSkipReason"] == "empty_extraction"
    assert fake_openai.calls == []


@pytest.mark.parametrize(
    ("url", "code"),
    [
        ("http://bucket.s3.amazonaws.com/a.pdf", "url_not_allowed"),
        ("https://evil.example.com/a.pdf", "url_not_allowed"),
        (f"https://bucket.{S3_HOST}/gone.pdf", "file_unavailable"),
    ],
    ids=["http", "not-allowlisted", "broken-link"],
)
def test_a_refused_url_is_400(make_client, mongo, s3, url, code):
    client = make_client(s3_allowed_hosts=S3_HOST)
    seed_document(mongo)
    s3.status = 404
    response = client.post(INGEST_URL, headers=INGEST_HEADERS, json={"url": url, "document_id": DOC_ID})
    assert (response.status_code, response.json()["error"]["code"]) == (400, code)
    assert document_status(mongo)["embeddingSkipReason"] == code


def test_unsafe_file_names_are_400(client, mongo):
    seed_document(mongo)
    body, headers = multipart_body({"document_id": DOC_ID}, "..\\report.pdf", REPORT)
    response = client.post(INGEST, content=body, headers={**INGEST_HEADERS, **headers})
    assert (response.status_code, response.json()["error"]["code"]) == (400, "unsafe_filename")


def test_a_declared_oversized_body_is_400_before_parsing(make_client):
    response = upload(make_client(max_upload_mb=1), bytes(3 * 1024 * 1024))
    assert (response.status_code, response.json()["error"]["code"]) == (400, "request_too_large")
    assert response.headers["X-Request-ID"] == response.json()["error"]["request_id"]


def test_a_streamed_oversized_body_is_cut_off(make_client):
    client = make_client(max_upload_mb=1)
    body, headers = multipart_body({"document_id": DOC_ID}, "big.pdf", bytes(3 * 1024 * 1024))
    response = client.post(INGEST, content=(part for part in [body]), headers={**INGEST_HEADERS, **headers})
    assert (response.status_code, response.json()["error"]["code"]) == (400, "request_too_large")


def test_other_routes_accept_at_most_1_mib(client):
    response = client.request("DELETE", DOC_URL, headers=INGEST_HEADERS, content=bytes(1024 * 1024 + 1))
    assert (response.status_code, response.json()["error"]["code"]) == (400, "request_too_large")


# --- 500 ---


def test_an_openai_failure_is_500_marks_failed_and_keeps_the_previous_rows(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    assert upload(client, max_vision_calls="0").status_code == 201
    kept = [row["_id"] for row in rows(mongo)]

    fake_openai.results = [status_error(openai.RateLimitError, 429)]
    response = upload(client, force="true", max_vision_calls="0")

    assert (response.status_code, response.json()["error"]["code"]) == (500, "upstream_unavailable")
    assert "Retry-After" not in response.headers
    assert document_status(mongo) == {"embeddingStatus": "failed", "documentParsedStatus": False}
    assert [row["_id"] for row in rows(mongo)] == kept
    assert [row["error_type"] for row in mongo[TEST_DB].api_usage.find({"status": "error"})] == ["RateLimitError"]


def test_a_file_server_5xx_is_500(make_client, mongo, s3):
    client = make_client(s3_allowed_hosts=S3_HOST)
    seed_document(mongo)
    s3.status = 503
    response = client.post(INGEST_URL, headers=INGEST_HEADERS, json={"url": FILE_URL, "document_id": DOC_ID})
    assert (response.status_code, response.json()["error"]["code"]) == (500, "fetch_failed")
    assert document_status(mongo)["embeddingStatus"] == "failed"


def test_an_unexpected_error_is_500_without_internals(make_client, mongo, monkeypatch):
    client = make_client(raise_server_exceptions=False)
    seed_document(mongo)

    def broken(*_args, **_kwargs):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(partner_pipeline, "extract_partner_chunks", broken)
    response = upload(client, headers={"X-Request-ID": "trace-500"})
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "An unexpected error occurred.", "request_id": "trace-500", "details": None}
    }
    assert document_status(mongo)["embeddingStatus"] == "failed"


def test_a_database_outage_is_500_and_never_hides_the_original_error(make_client, mongo, fake_openai, monkeypatch, caplog):
    client = make_client(raise_server_exceptions=False)
    seed_document(mongo)
    fake_openai.results = [embed_inputs]

    def no_servers(*_args, **_kwargs):
        raise ServerSelectionTimeoutError("no servers available")

    monkeypatch.setattr(PartnerTenantStore, "commit_embeddings", no_servers)
    monkeypatch.setattr(PartnerTenantStore, "mark_failed", no_servers)
    with caplog.at_level(logging.ERROR):
        response = upload(client, max_vision_calls="0")
    assert (response.status_code, response.json()["error"]["code"]) == (500, "database_unavailable")
    assert f"Could not record the failure of document {DOC_ID}" in caplog.text


# --- vision budget and failures stay inside a 201 ---


def test_the_vision_cap_leaves_the_smallest_figures_pending(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [text_response("Largest figure."), embed_inputs]
    response = upload(client, gallery_pdf_bytes(), filename="gallery.pdf", max_vision_calls="1")
    assert response.status_code == 201
    assert response.json()["counts"]["figures"] == {
        "candidates": 3, "skipped": 0, "summarized": 1, "cached": 0, "pending": 2, "failed": 0,
    }  # fmt: skip
    figures = [row["chunkData"] for row in rows(mongo) if row["chunkData"].startswith("Figure")]
    assert sum(chunk.startswith("Figure (page 1): Largest figure.") for chunk in figures) == 1
    assert sum(chunk.startswith("Figure (page 1): Caption: ") for chunk in figures) == 2


def test_a_failed_vision_call_warns_and_the_figure_keeps_its_caption(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [status_error(openai.InternalServerError, 500, "Server error."), text_response("Bars."), embed_inputs]
    response = upload(client)
    assert response.status_code == 201
    assert response.json()["warnings"] == [
        "A figure on page 2 could not be summarised (UpstreamUnavailableError); it is indexed by its caption."
    ]
    assert mongo[TEST_DB].figure_summaries.count_documents({}) == 1  # only the success is cached


def test_a_malformed_client_tag_is_dropped(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    upload(client, max_vision_calls="0", headers={"X-Client-Tag": "Not Valid!"})
    assert mongo[TEST_DB].api_usage.find_one()["client_tag"] is None


# --- GET and DELETE ---


def test_get_reports_status_and_row_count(client, mongo, fake_openai):
    seed_document(mongo, embeddingStatus="skipped", documentParsedStatus=False, embeddingSkipReason="corrupt_file")
    response = client.get(DOC_URL, headers=INGEST_HEADERS)
    assert response.status_code == 200
    assert response.json() == {
        "document_id": DOC_ID,
        "tenant_id": "TAMARA",
        "embedding_status": "skipped",
        "document_parsed_status": False,
        "embedding_skip_reason": "corrupt_file",
        "chunks": 0,
    }
    fake_openai.results = [embed_inputs]
    upload(client, max_vision_calls="0")
    body = client.get(DOC_URL, headers=INGEST_HEADERS).json()
    assert (body["embedding_status"], body["document_parsed_status"], body["embedding_skip_reason"], body["chunks"]) == (
        "done",
        True,
        None,
        5,
    )


@pytest.mark.parametrize(
    ("url", "status", "code"),
    [
        (DOC_URL, 404, "document_not_found"),
        ("/api/v1/documents/not-an-id", 400, "validation_error"),
        (f"{DOC_URL}?tenant_id=bad%20tenant", 400, "validation_error"),
    ],
)
def test_get_rejects_unknown_and_malformed_ids(client, url, status, code):
    response = client.get(url, headers=INGEST_HEADERS)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)


def test_delete_removes_the_rows_and_is_repeatable(client, mongo, fake_openai):
    seed_document(mongo)
    mongo[TEST_DB].document_vector_embeddings.insert_many(
        [{"documentId": DOC_ID, "chunkNumber": n} for n in range(3)] + [{"documentId": OTHER_DOC_ID, "chunkNumber": 0}]
    )
    response = client.delete(DOC_URL, headers=INGEST_HEADERS)
    assert (response.status_code, response.json()) == (200, {"document_id": DOC_ID, "tenant_id": "TAMARA", "chunks_deleted": 3})
    assert client.delete(DOC_URL, headers=INGEST_HEADERS).json()["chunks_deleted"] == 0
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({}) == 1  # another document's row stays
    assert document_status(mongo) == {}  # the partner's row is left alone


def test_delete_while_processing_is_409(client, mongo):
    seed_document(mongo, embeddingStatus="processing")
    response = client.delete(DOC_URL, headers=INGEST_HEADERS)
    assert (response.status_code, response.json()["error"]["code"]) == (409, "document_processing")


# --- tenant databases ---


def test_by_default_every_tenant_writes_inside_mongodb_db(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    assert upload(client, tenant_id="ACME", max_vision_calls="0").status_code == 201
    assert len(rows(mongo)) == 5
    assert "ACME" not in mongo.list_database_names()


def test_tenant_databases_route_rows_to_the_tenant_and_usage_to_mongodb_db(make_client, mongo, fake_openai):
    client = make_client(partner_use_tenant_db=True)
    seed_document(mongo, db="ACME")
    fake_openai.results = [embed_inputs]
    response = upload(client, tenant_id="ACME", max_vision_calls="0")
    assert response.status_code == 201, response.text
    assert len(rows(mongo, db="ACME")) == 5 and rows(mongo) == []
    assert document_status(mongo, db="ACME")["embeddingStatus"] == "done"
    assert mongo[TEST_DB].api_usage.count_documents({"project_id": "ACME"}) == 1
    assert client.get(f"{DOC_URL}?tenant_id=ACME", headers=INGEST_HEADERS).json()["chunks"] == 5


def test_document_ids_are_stored_as_strings(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    upload(client, max_vision_calls="0")
    assert {type(row["documentId"]) for row in rows(mongo)} == {str}
    assert mongo[TEST_DB].documents.find_one({"_id": ObjectId(DOC_ID)})["embeddingStatus"] == "done"


def test_a_plain_pdf_needs_no_vision_call(client, mongo, fake_openai):
    seed_document(mongo)
    fake_openai.results = [embed_inputs]
    response = upload(client, pdf_bytes(pages=2), filename="plain.pdf")
    assert (response.status_code, response.json()["chunks_created"]) == (201, 2)
    assert [endpoint for endpoint, _ in fake_openai.calls] == ["embeddings.create"]
