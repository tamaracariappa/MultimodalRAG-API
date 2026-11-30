"""Ingest jobs (PLAN.md §3.8 B-C, §5.4): the generation swap, the vision cache and cap, rollback
that keeps the previous version live, and the shared MuPDF lock. Jobs run inline."""

import hashlib
import threading

import openai
import pymupdf
import pytest

from app.config import config_fingerprint
from app.extractors import pdf
from app.rag import ingest as ingest_module
from app.storage.mongo_store import utcnow
from app.validation import uploads
from factories import INGEST_HEADERS, QUERY_HEADERS, gallery_pdf_bytes, report_pdf_bytes
from fake_openai import embed_inputs, embedding_response, status_error, text_response

REPORT = report_pdf_bytes()
REPORT_FILE = f"{hashlib.sha256(REPORT).hexdigest()}.pdf"
CHANGED = report_pdf_bytes("Revenue fell in every region this quarter.")
CHANGED_FILE = f"{hashlib.sha256(CHANGED).hexdigest()}.pdf"


def ingest(client, content=REPORT, *, filename="report.pdf", source_id="doc-pdf-1", headers=None, **fields):
    return client.post(
        "/api/v1/documents/ingest",
        headers={**INGEST_HEADERS, **(headers or {})},
        data={"project_id": "demo", "source_id": source_id, **fields},
        files={"file": (filename, content)},
    )


def job_of(db, response):
    return db.jobs.find_one({"_id": response.json()["job_id"]})


def queue(fake_openai, *summaries):
    """The calls one ingest makes: a vision summary per uncached figure, then one embeddings batch."""
    fake_openai.results = [text_response(summary) for summary in summaries] + [embed_inputs]


def stored_files(upload_dir):
    return sorted(path.name for path in upload_dir.rglob("*") if path.is_file())


def test_ingest_publishes_one_complete_version(client, db, fake_openai, upload_dir):
    queue(fake_openai, "A gray checkerboard.", "A bar chart of bars A to D.")
    response = ingest(client, headers={"X-Client-Tag": "pytest", "X-Request-ID": "req-ingest-1"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    polled = client.get(f"/api/v1/jobs/{job_id}", headers=INGEST_HEADERS).json()
    assert (polled["status"], polled["stage"], polled["error"]) == ("succeeded", "publishing", None)
    assert polled["counts"] == {
        "units": 2,
        "parents": 5,
        "chunks": 5,
        "by_type": {"text": 2, "table": 1, "figure": 2},
        "figures": {"candidates": 3, "skipped": 1, "summarized": 2, "cached": 0, "pending": 0, "failed": 0},
        "ocr": {"detected": 0, "transcribed": 0, "cached": 0, "skipped_cap": 0, "failed": 0},
    }
    assert polled["usage"]["calls"] == 3
    assert set(polled["usage"]["by_operation"]) == {"embedding", "vision_summary"}

    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["active_ingest_id"], source["current_job_id"]) == ("ready", job_id, job_id)
    assert (source["filename"], source["file_type"], source["size_bytes"]) == ("report.pdf", "pdf", len(REPORT))
    assert source["config_fingerprint"] == config_fingerprint(client.app.state.settings)
    assert source["counts"] == polled["counts"]
    assert source["figure_skips"] == {
        "by_reason": {"inside_table_or_image": 1},
        "samples": [{"unit": 1, "kind": "vector", "reason": "inside_table_or_image", "bbox": [72.0, 200.0, 432.0, 260.0]}],
    }
    assert (source["warnings"], source["last_error"]) == ([], None)

    parents = {parent["_id"]: parent for parent in db.parents.find()}
    chunks = list(db.chunks.find())
    assert {row["ingest_id"] for row in [*parents.values(), *chunks]} == {job_id}
    assert sorted(parent["content_type"] for parent in parents.values()) == ["figure", "figure", "table", "text", "text"]
    for chunk in chunks:
        parent = parents[chunk["parent_id"]]
        assert (chunk["content_type"], chunk["locator"], chunk["project_id"]) == (parent["content_type"], parent["locator"], "demo")
        assert len(chunk["embedding"]) == 1536
        assert chunk["text"].startswith("report.pdf | page ")
    raster = next(p for p in parents.values() if p.get("figure_locator", {}).get("kind") == "pdf_raster")
    assert (raster["vision_status"], raster["locator"], raster["file_hash"]) == ("done", {"page": 2}, source["file_hash"])
    assert raster["text"].startswith("report.pdf | page 2\nA gray checkerboard.\n\nCaption: The checker figure")
    first_vision = next(request for endpoint, request in fake_openai.calls if endpoint == "responses.create")
    assert "Text printed around the figure: The checker figure" in first_vision["input"][0]["content"][0]["text"]

    rows = list(db.api_usage.find({"job_id": job_id}))
    assert sorted(row["operation"] for row in rows) == ["embedding", "vision_summary", "vision_summary"]
    attribution = {(row["project_id"], row["source_id"], row["request_id"], row["client_tag"]) for row in rows}
    assert attribution == {("demo", "doc-pdf-1", "req-ingest-1", "pytest")}
    assert db.figure_summaries.count_documents({"job_id": job_id}) == 2
    assert stored_files(upload_dir) == [REPORT_FILE]


def test_an_identical_reupload_is_unchanged_and_calls_nothing(client, fake_openai):
    queue(fake_openai, "One.", "Two.")
    ingest(client)
    seen = len(fake_openai.calls)
    again = ingest(client)
    assert (again.status_code, again.json()) == (200, {"job_id": None, "source_id": "doc-pdf-1", "status": "unchanged"})
    assert len(fake_openai.calls) == seen


def test_a_missing_live_chunk_forces_a_reingest(client, db, fake_openai):
    queue(fake_openai, "One.", "Two.")
    first = ingest(client).json()["job_id"]
    db.chunks.delete_one({"ingest_id": first})  # the manifest says 5 chunks, the index holds 4
    queue(fake_openai)  # both figures come from the cache now
    again = ingest(client)
    assert again.status_code == 202
    second = again.json()["job_id"]
    assert db.sources.find_one({"_id": "doc-pdf-1"})["active_ingest_id"] == second
    assert [chunk["ingest_id"] for chunk in db.chunks.find()] == [second] * 5


def test_force_reingest_reuses_every_cached_summary(client, db, fake_openai, upload_dir):
    queue(fake_openai, "One.", "Two.")
    first = ingest(client).json()["job_id"]
    queue(fake_openai)
    second = job_of(db, ingest(client, force="true"))
    assert second["status"] == "succeeded"
    assert (second["counts"]["figures"]["cached"], second["counts"]["figures"]["summarized"]) == (2, 0)
    assert [endpoint for endpoint, _ in fake_openai.calls].count("responses.create") == 2  # the first ingest's only
    assert db.figure_summaries.count_documents({}) == 2
    assert db.parents.count_documents({"ingest_id": first}) == db.chunks.count_documents({"ingest_id": first}) == 0
    assert stored_files(upload_dir) == [REPORT_FILE]  # same bytes: the live original is kept


def test_a_new_version_replaces_the_rows_and_the_original(client, db, fake_openai, upload_dir):
    queue(fake_openai, "One.", "Two.")
    ingest(client)
    queue(fake_openai)  # the changed PDF has the same figures: cache hits
    second = job_of(db, ingest(client, CHANGED))
    assert second["status"] == "succeeded"
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["active_ingest_id"], source["file_hash"]) == ("ready", second["_id"], CHANGED_FILE[:-4])
    assert {row["ingest_id"] for row in [*db.parents.find(), *db.chunks.find()]} == {second["_id"]}
    assert "Revenue fell" in db.parents.find_one({"content_type": "text", "locator": {"page": 1}})["text"]
    assert stored_files(upload_dir) == [CHANGED_FILE]


def test_embedding_failure_mid_job_rolls_back_and_keeps_the_live_version(client, db, fake_openai, upload_dir, monkeypatch):
    queue(fake_openai, "One.", "Two.")
    first = ingest(client).json()["job_id"]
    live_chunks = sorted(chunk["_id"] for chunk in db.chunks.find())
    monkeypatch.setattr(ingest_module, "EMBED_BATCH", 2)  # three batches; the second one fails
    fake_openai.results = [embed_inputs, status_error(openai.RateLimitError, 429)]
    failed = job_of(db, ingest(client, CHANGED))

    assert (failed["status"], failed["stage"]) == ("failed", "embedding")
    assert failed["error"] == {"type": "UpstreamUnavailableError", "message": "The AI service is unavailable; retry shortly."}
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["active_ingest_id"], source["last_error"]) == ("failed", first, failed["error"])
    assert source["file_hash"] == REPORT_FILE[:-4]  # the live fields still describe the previous version
    assert db.chunks.count_documents({"ingest_id": failed["_id"]}) == db.parents.count_documents({"ingest_id": failed["_id"]}) == 0
    assert sorted(chunk["_id"] for chunk in db.chunks.find()) == live_chunks
    assert stored_files(upload_dir) == [REPORT_FILE]  # the failed upload is removed
    assert [row["error_type"] for row in db.api_usage.find({"job_id": failed["_id"], "status": "error"})] == ["RateLimitError"]
    figure = db.parents.find_one({"content_type": "figure"})
    assert client.get(f"/api/v1/figures/{figure['_id']}", headers=QUERY_HEADERS).status_code == 200  # still live


def test_a_failed_force_reingest_keeps_the_shared_original(client, db, fake_openai, upload_dir):
    queue(fake_openai, "One.", "Two.")
    first = ingest(client).json()["job_id"]
    fake_openai.results = [status_error(openai.RateLimitError, 429)]
    assert job_of(db, ingest(client, force="true"))["status"] == "failed"
    assert db.sources.find_one({"_id": "doc-pdf-1"})["active_ingest_id"] == first
    assert stored_files(upload_dir) == [REPORT_FILE]  # the failed job's file is the live one: kept


def test_the_vision_cap_summarises_the_largest_figures_and_leaves_the_rest_pending(make_client, db, fake_openai):
    client = make_client(max_vision_calls_per_ingest=2)
    queue(fake_openai, "Largest figure.", "Middle figure.")
    done = job_of(db, ingest(client, gallery_pdf_bytes(), filename="gallery.pdf", source_id="doc-pdf-2"))
    assert done["status"] == "succeeded"
    assert done["counts"]["figures"] == {"candidates": 3, "skipped": 0, "summarized": 2, "cached": 0, "pending": 1, "failed": 0}
    figures = sorted(db.parents.find({"content_type": "figure"}), key=lambda parent: parent["area"], reverse=True)
    assert [figure["vision_status"] for figure in figures] == ["done", "done", "pending"]
    assert [figure["text"].split("\n")[1] for figure in figures[:2]] == ["Largest figure.", "Middle figure."]
    pending = figures[2]
    assert pending["text"] == f"gallery.pdf | page 1\nCaption: {pending['caption']}"
    assert db.chunks.count_documents({"parent_id": pending["_id"]}) == 1  # findable by its caption


def test_a_vision_failure_marks_the_figure_failed_and_the_job_still_succeeds(client, db, fake_openai):
    fake_openai.results = [status_error(openai.InternalServerError, 500, "Server error."), text_response("Bars."), embed_inputs]
    done = job_of(db, ingest(client))
    assert done["status"] == "succeeded"
    assert (done["counts"]["figures"]["failed"], done["counts"]["figures"]["summarized"]) == (1, 1)
    assert db.sources.find_one({"_id": "doc-pdf-1"})["warnings"] == [
        "A figure on page 2 could not be summarised (UpstreamUnavailableError); it is indexed by its caption."
    ]
    failed = db.parents.find_one({"vision_status": "failed"})
    assert failed["figure_locator"]["kind"] == "pdf_raster"  # the largest figure was tried first
    assert failed["text"] == f"report.pdf | page 2\nCaption: {failed['caption']}"
    assert db.chunks.count_documents({"parent_id": failed["_id"]}) == 1
    assert db.figure_summaries.count_documents({}) == 1  # only the success is cached


def test_a_wrong_vector_length_fails_the_job_and_leaves_nothing(client, db, fake_openai, upload_dir):
    fake_openai.results = [text_response("One."), text_response("Two."), embedding_response(5, dimensions=3)]
    failed = job_of(db, ingest(client))
    assert (failed["status"], failed["error"]["type"]) == ("failed", "UpstreamUnavailableError")
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["active_ingest_id"]) == ("failed", None)
    assert db.chunks.count_documents({}) == db.parents.count_documents({}) == 0
    assert stored_files(upload_dir) == []
    assert [row["error_type"] for row in db.api_usage.find({"operation": "embedding"})] == ["dimension_mismatch"]


def test_a_blank_document_publishes_an_empty_version(client, db, fake_openai):
    with pymupdf.open() as document:
        document.new_page()
        blank = document.tobytes()
    done = job_of(db, ingest(client, blank, filename="blank.pdf", source_id="doc-blank"))
    assert (done["status"], done["counts"]["parents"], done["counts"]["chunks"]) == ("succeeded", 0, 0)
    assert db.sources.find_one({"_id": "doc-blank"})["status"] == "ready"
    assert fake_openai.calls == []


def test_a_busy_source_beats_the_unchanged_rule(client, db):
    now, live = utcnow(), "a" * 32
    db.sources.insert_one(
        {
            "_id": "doc-pdf-1",
            "project_id": "demo",
            "status": "queued",  # another version is queued to replace the live one
            "current_job_id": "b" * 32,
            "active_ingest_id": live,
            "file_hash": REPORT_FILE[:-4],
            "config_fingerprint": config_fingerprint(client.app.state.settings),
            "counts": {"chunks": 1},
            "created_at": now,
            "updated_at": now,
        }
    )
    db.chunks.insert_one({"source_id": "doc-pdf-1", "ingest_id": live})
    response = ingest(client)  # the live file again: "unchanged" would be a lie
    assert (response.status_code, response.json()["error"]["code"]) == (409, "source_busy")


def test_a_job_cancelled_before_its_claim_is_left_alone(client, db):
    db.jobs.insert_one({"_id": "c" * 32, "status": "cancelled", "source_id": "s1"})
    client.app.state.jobs.run_job("c" * 32)
    assert db.jobs.find_one({"_id": "c" * 32})["status"] == "cancelled"


def test_a_job_whose_source_a_delete_took_is_cancelled(client, db):
    db.sources.insert_one({"_id": "s1", "project_id": "demo", "status": "deleting", "current_job_id": "c" * 32})
    db.jobs.insert_one({"_id": "c" * 32, "status": "queued", "source_id": "s1"})
    client.app.state.jobs.run_job("c" * 32)
    job = db.jobs.find_one({"_id": "c" * 32})
    assert (job["status"], job["finished_at"] is not None) == ("cancelled", True)


def test_a_lost_lock_at_the_flip_rolls_back(client, db, fake_openai, monkeypatch):
    queue(fake_openai, "One.", "Two.")
    monkeypatch.setattr(client.app.state.store, "publish", lambda *_args: False)
    failed = job_of(db, ingest(client))
    assert failed["error"] == {"type": "RuntimeError", "message": "Ingestion failed; see the server log."}
    assert db.parents.count_documents({}) == db.chunks.count_documents({}) == 0


def test_unexpected_errors_are_logged_never_raised(client, monkeypatch, caplog):
    def database_gone(_job_id):
        raise ConnectionError("MongoDB went away")

    monkeypatch.setattr(client.app.state.store, "claim_job", database_gone)
    client.app.state.jobs.run_job("d" * 32)
    assert f"Ingest job {'d' * 32} stopped unexpectedly" in caplog.text


class SpyLock:
    """Counts acquisitions and knows whether it is held."""

    def __init__(self):
        self._lock = threading.Lock()
        self.entries = 0
        self.held = False

    def __enter__(self):
        self._lock.acquire()
        self.entries += 1
        self.held = True
        return self

    def __exit__(self, *exc_info):
        self.held = False
        self._lock.release()


def test_one_mupdf_lock_is_held_for_every_page_and_render(client, db, fake_openai, monkeypatch):
    assert pdf.MUPDF_LOCK is uploads.MUPDF_LOCK  # upload validation and extraction share one lock
    spy = SpyLock()
    monkeypatch.setattr(pdf, "MUPDF_LOCK", spy)
    calls = []
    for owner, name in [
        (pymupdf.Page, "get_image_info"),
        (pymupdf.Page, "find_tables"),
        (pymupdf.Page, "get_text"),
        (pymupdf.Page, "get_pixmap"),
        (pymupdf.Document, "extract_image"),
    ]:

        def checked(*args, _original=getattr(owner, name), _name=name, **kwargs):
            calls.append((_name, spy.held))
            return _original(*args, **kwargs)

        monkeypatch.setattr(owner, name, checked)
    queue(fake_openai, "One.", "Two.")
    assert job_of(db, ingest(client))["status"] == "succeeded"
    assert {name for name, _ in calls} == {"get_image_info", "find_tables", "get_text", "get_pixmap", "extract_image"}
    assert all(held for _, held in calls)
    # open and close, image info and extraction per page (2 pages), one render per vision call (2)
    assert spy.entries == 2 + 2 * 2 + 2


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6-luna"])
def test_the_summary_key_covers_pixels_model_and_prompt(model):
    key = ingest_module.summary_key("pixels", model)
    assert key == hashlib.sha256(f"pixels|{model}|{ingest_module.PROMPT_SHA}".encode()).hexdigest()
    assert key != ingest_module.summary_key("other pixels", model)
