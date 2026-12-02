"""The BullMQ worker (app/worker.py) and the test producer (scripts/enqueue_test_job.py), fully
mocked: bullmq.Worker and bullmq.Queue are fakes, the worker's one MongoClient is a recorded
mongomock client over one shared store, the file server is an httpx.MockTransport and OpenAI is
FakeOpenAI. No Redis, no network."""

import asyncio
import json
import logging
import os
import re
import signal
import threading
import time
from types import SimpleNamespace

import httpx
import mongomock
import openai
import pytest
from bson import json_util
from bullmq import UnrecoverableError
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError

from app import worker
from app.errors import AppError, RateLimitExceededError
from app.rag.openai_client import AIClient
from app.storage import partner_store
from app.storage.partner_store import PartnerTenantStore
from factories import (
    DOC_ID,
    OTHER_DOC_ID,
    S3_HOST,
    TEST_DB,
    blank_pdf_bytes,
    document_status,
    flat_png,
    make_settings,
    report_pdf_bytes,
    seed_document,
    temp_files,
)
from fake_openai import SUMMARY, FakeOpenAI, chat_response, embed_inputs, on, status_error, text_response, timeout_error
from scripts import enqueue_test_job

URL = f"https://bucket.{S3_HOST}/docs/report.pdf?X-Amz-Signature=very-secret"
PAYLOAD = {"tenantId": "TAMARA", "documentId": DOC_ID, "url": URL, "source": "s3", "building": "TowerA"}
DONE = {"embeddingStatus": "done", "documentParsedStatus": True}
REQUIRED_USAGE_FIELDS = {
    "tenantId",
    "documentId",
    "model",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "date",
    "operation",
    "estimated_cost_usd",
    "status",
    "ts",
}


@pytest.fixture
def settings(upload_dir, tmp_path):
    return make_settings(
        upload_dir, s3_allowed_hosts=S3_HOST, max_vision_calls_per_ingest=1, usage_fallback_path=tmp_path / "usage.jsonl"
    )


@pytest.fixture
def s3(monkeypatch):
    """Every httpx.Client the worker makes is served by a MockTransport with `s3.content`."""
    real_client = httpx.Client
    server = SimpleNamespace(content=report_pdf_bytes(), status=200)

    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(405)
        return httpx.Response(server.status, content=server.content if server.status == 200 else b"")

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    return server


@pytest.fixture
def connections(monkeypatch, mongo):
    """Every MongoClient mongo_client makes: mongomock over the shared `mongo` store, recorded with
    its options and whether it was closed. `shared()`: exactly one client, still open."""

    class Client(mongomock.MongoClient):
        def __init__(self, uri, **options):
            super().__init__(tz_aware=True, _store=mongo._store)
            self.options, self.closed = options, False
            made.append(self)

        def close(self):
            self.closed = True

    made = []
    monkeypatch.setattr(partner_store, "MongoClient", Client)
    return SimpleNamespace(made=made, shared=lambda: len(made) == 1 and not made[0].closed)


def job(name="embed-pdf", data=None, job_id="7"):
    return SimpleNamespace(name=name, data=PAYLOAD if data is None else data, id=job_id)


def processor(settings, fake, queue="pdf-embedding"):
    """A queue's processor on one client, as main() makes them."""
    return worker.make_processor(queue, settings=settings, ai=AIClient(settings, fake), mongo=partner_store.mongo_client(settings))


def run(settings, fake, the_job=None, queue="pdf-embedding"):
    return asyncio.run(processor(settings, fake, queue)(the_job or job(), "token"))


def vision():
    return text_response("A gray checkerboard.")


def usage_rows(mongo):
    return list(mongo[TEST_DB].api_usage.find())


def down(*_args, **_kwargs):
    raise ServerSelectionTimeoutError("no servers available")


# --- payload ---


def test_the_payload_keeps_known_fields_and_ignores_the_rest():
    payload = worker.BullMQJobPayload.model_validate(PAYLOAD | {"priority": 5, "uploadedBy": "someone"})
    assert payload.model_dump() == PAYLOAD
    bare = worker.BullMQJobPayload.model_validate({"tenantId": "TAMARA", "documentId": DOC_ID, "url": URL})
    assert (bare.building, bare.source) == (None, "")
    assert worker.BullMQJobPayload.model_validate(PAYLOAD | {"building": {"id": 3}}).building == {"id": 3}


@pytest.mark.parametrize(
    "changes",
    [{"documentId": "not-an-object-id"}, {"documentId": DOC_ID + "0"}, {"url": ""}, {"tenantId": ""}, {"tenantId": "a b"}],
    ids=["document-id", "document-id-too-long", "empty-url", "empty-tenant", "tenant-chars"],
)
def test_invalid_payloads_are_rejected(changes):
    with pytest.raises(ValidationError):
        worker.BullMQJobPayload.model_validate(PAYLOAD | changes)
    with pytest.raises(worker.InvalidJobError) as raised:
        worker.parse_payload(PAYLOAD | changes)
    assert isinstance(raised.value, ValueError) and isinstance(raised.value, UnrecoverableError)
    assert "very-secret" not in str(raised.value)  # field names only, never the URL
    assert raised.value.__cause__ is None and raised.value.__suppress_context__  # no pydantic text in Redis


def test_missing_fields_are_named():
    with pytest.raises(worker.InvalidJobError, match=r"Invalid job data: documentId, url\."):
        worker.parse_payload({"tenantId": "TAMARA"})


# --- queues, job names and options ---


def test_queues_job_names_and_worker_options_come_from_settings(settings):
    assert worker.job_names(settings) == {"pdf-embedding": "embed-pdf", "image-ocr": "ocr-image"}
    assert worker.worker_options(settings)["concurrency"] == 1  # MUPDF_LOCK: scale with processes
    custom = make_settings(
        settings.upload_dir,
        redis_host="redis.internal",
        redis_port=6380,
        bullmq_prefix="partner",
        bullmq_concurrency=4,
        bullmq_lock_duration_ms=300000,
        bullmq_pdf_queue="pdfs",
    )
    assert worker.job_names(custom) == {"pdfs": "embed-pdf", "image-ocr": "ocr-image"}
    assert worker.worker_options(custom) == {
        "connection": {"host": "redis.internal", "port": 6380},
        "prefix": "partner",
        "concurrency": 4,
        "lockDuration": 300000,
    }


@pytest.mark.parametrize(("queue", "wrong"), [("pdf-embedding", "ocr-image"), ("image-ocr", "embed-pdf")])
def test_a_job_name_that_does_not_match_its_queue_fails_fast(settings, mongo, connections, queue, wrong):
    with pytest.raises(ValueError, match=f"runs jobs named .* not '{wrong}'"):
        run(settings, FakeOpenAI(), job(wrong), queue)
    assert mongo.list_database_names() == []


def test_bad_job_data_fails_without_touching_anything(settings, mongo, connections):
    seed_document(mongo)
    with pytest.raises(worker.InvalidJobError):
        run(settings, FakeOpenAI(), job(data={"tenantId": "TAMARA"}))
    assert document_status(mongo) == {} and mongo[TEST_DB].list_collection_names() == ["documents"]


# --- a successful job ---


@pytest.mark.parametrize(("queue", "name"), [("pdf-embedding", "embed-pdf"), ("image-ocr", "ocr-image")])
def test_a_job_writes_its_rows_summary_and_usage_to_the_tenant_database(
    settings, mongo, s3, connections, upload_dir, monkeypatch, caplog, queue, name
):
    seed_document(mongo)
    offloaded = []
    real_to_thread = asyncio.to_thread

    async def spy(fn, /, *args, **kwargs):
        offloaded.append(fn)
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy)
    with caplog.at_level(logging.INFO, logger="app.worker"):
        result = run(settings, FakeOpenAI(vision(), embed_inputs, chat_response()), job(name), queue)

    assert offloaded == [worker.run_job]
    assert (result["documentId"], result["tenantId"], result["chunksCreated"], result["summarySaved"]) == (DOC_ID, "TAMARA", 5, True)
    assert result["counts"]["figures"]["summarized"] == 1 and result["usage"]["calls"] == 3
    json.dumps(result)  # BullMQ stores the return value as JSON

    # Only DOCUMENTATION_<tenantId>, only its three collections; never figure_summaries.
    assert mongo.list_database_names() == [TEST_DB]
    assert set(mongo[TEST_DB].list_collection_names()) == {"documents", "document_vector_embeddings", "api_usage"}
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({"documentId": DOC_ID}) == 5
    assert document_status(mongo) == DONE | {"summary": SUMMARY}

    rows = usage_rows(mongo)
    assert sorted(row["operation"] for row in rows) == ["embedding", "summary", "vision_summary"]
    for row in rows:
        assert REQUIRED_USAGE_FIELDS <= row.keys()
        assert (row["tenantId"], row["documentId"], row["job_id"], row["status"]) == ("TAMARA", DOC_ID, "7", "success")
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["date"]) and row["date"] == row["ts"].date().isoformat()
    assert temp_files(upload_dir) == []

    messages = [record.getMessage() for record in caplog.records if record.name == "app.worker"]
    events = [message for message in messages if message.startswith("job ")]
    assert [event.split(" ", 2)[1] for event in events] == ["start", "complete"]
    assert json.loads(events[0].split(" ", 2)[2]) == {
        "queue": queue,
        "job_id": "7",
        "job_name": name,
        "tenantId": "TAMARA",
        "documentId": DOC_ID,
        "source": "s3",
        "building": True,
    }
    assert messages[1:-1] == [  # the stage lines, between job start and job complete
        f"[{DOC_ID}] job accepted, status=processing",
        f"[{DOC_ID}] file ready (pdf, report.pdf)",
        f"[{DOC_ID}] extracted 5 chunks",
        f"[{DOC_ID}] embeddings generated (5 vectors)",
        f"[{DOC_ID}] summary ready",
        f"[{DOC_ID}] saved to {TEST_DB} (done)",
    ]
    assert "very-secret" not in caplog.text and "X-Amz" not in caplog.text and S3_HOST not in caplog.text


def test_jobs_share_one_client_and_never_close_it(settings, mongo, s3, connections):
    seed_document(mongo)
    seed_document(mongo, OTHER_DOC_ID)
    process = processor(settings, FakeOpenAI(vision(), embed_inputs, chat_response(), vision(), embed_inputs, chat_response()))
    for document_id in (DOC_ID, OTHER_DOC_ID):
        asyncio.run(process(job(data=PAYLOAD | {"documentId": document_id}), "token"))
    assert connections.shared()  # start, commit and usage of both jobs went through it
    assert document_status(mongo) == document_status(mongo, OTHER_DOC_ID) == DONE | {"summary": SUMMARY}


def test_embeddings_and_the_summary_run_at_the_same_time(settings, mongo, s3, connections):
    seed_document(mongo)
    both = threading.Barrier(2, timeout=10)  # broken unless the two calls are in flight together

    def embedding(**request):
        both.wait()
        time.sleep(0.05)  # finishes last, yet its ledger row comes first
        return embed_inputs(**request)

    def summary(**request):
        both.wait()
        return chat_response()

    result = run(settings, FakeOpenAI(vision(), on("embeddings.create", embedding), on("chat.completions.create", summary)))
    assert (result["chunksCreated"], result["summarySaved"]) == (5, True)
    assert [row["operation"] for row in usage_rows(mongo)] == ["vision_summary", "embedding", "summary"]
    assert document_status(mongo) == DONE | {"summary": SUMMARY}


def test_a_rerun_job_replaces_the_rows(settings, mongo, s3, connections):
    seed_document(mongo)
    first = run(settings, FakeOpenAI(vision(), embed_inputs, chat_response()))
    again = run(settings, FakeOpenAI(vision(), embed_inputs, chat_response()), job(job_id="8"))  # a retry or a re-queued file
    assert first["chunksCreated"] == again["chunksCreated"] == 5
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({}) == 5
    assert len(usage_rows(mongo)) == 6


# --- the summary ---


@pytest.mark.parametrize(
    "answer",
    [chat_response("   "), chat_response("I couldn't find enough text to summarise."), chat_response("No information.")],
    ids=["empty", "couldnt-find", "no-information"],
)
def test_an_empty_or_refusing_summary_is_not_saved(settings, mongo, s3, connections, answer):
    seed_document(mongo, summary="The partner's own summary.")
    result = run(settings, FakeOpenAI(vision(), embed_inputs, answer))
    assert result["summarySaved"] is False
    assert document_status(mongo) == DONE | {"summary": "The partner's own summary."}


@pytest.mark.parametrize(
    "failure",
    [status_error(openai.RateLimitError, 429), status_error(openai.InternalServerError, 500, "Boom."), timeout_error()],
    ids=["rate-limited", "server-error", "timeout"],
)
def test_a_failed_summary_leaves_the_document_done_and_its_summary_untouched(settings, mongo, s3, connections, failure):
    seed_document(mongo)
    result = run(settings, FakeOpenAI(vision(), embed_inputs, failure))
    assert result["summarySaved"] is False and result["chunksCreated"] == 5
    assert document_status(mongo) == DONE
    assert [row["status"] for row in usage_rows(mongo) if row["operation"] == "summary"] == ["error"]


def test_a_summary_that_cannot_be_saved_still_completes_the_job(settings, mongo, s3, connections, monkeypatch):
    seed_document(mongo)
    monkeypatch.setattr(PartnerTenantStore, "save_summary", down)
    result = run(settings, FakeOpenAI(vision(), embed_inputs, chat_response()))
    assert result["summarySaved"] is False
    assert document_status(mongo) == DONE
    assert len(usage_rows(mongo)) == 3


# --- rate limits ---


@pytest.mark.parametrize(
    ("results", "calls"),
    [
        ([status_error(openai.RateLimitError, 429)], ["vision_summary"]),
        (  # the summary runs alongside the embedding, so it is spent and on the ledger too
            [vision(), on("embeddings.create", status_error(openai.RateLimitError, 429)), chat_response()],
            ["vision_summary", "embedding", "summary"],
        ),
    ],
    ids=["during-vision", "during-embedding"],
)
def test_a_rate_limit_is_retried_later_and_never_marks_the_document_failed(
    settings, mongo, s3, connections, upload_dir, caplog, results, calls
):
    seed_document(mongo, embeddingStatus="pending")
    with caplog.at_level(logging.WARNING, logger="app.worker"), pytest.raises(RateLimitExceededError) as raised:
        run(settings, FakeOpenAI(*results))
    assert not isinstance(raised.value, UnrecoverableError)  # BullMQ retries it after its backoff
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    assert document_status(mongo) == {"embeddingStatus": "pending"}  # back to what it was
    assert [row["operation"] for row in usage_rows(mongo)] == calls  # what was spent is still on the ledger
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({}) == 0
    assert temp_files(upload_dir) == [] and connections.shared()
    assert '"error": "rate_limited"' in caplog.text


# --- failures ---


def test_a_transient_failure_is_retryable_and_cleans_up(settings, mongo, s3, connections, upload_dir, monkeypatch, caplog):
    seed_document(mongo)

    def broken(*_args, **_kwargs):
        raise RuntimeError("extractor crashed")

    monkeypatch.setattr(worker, "extract_partner_chunks", broken)
    with caplog.at_level(logging.WARNING, logger="app.worker"), pytest.raises(RuntimeError) as raised:
        run(settings, FakeOpenAI())
    assert not isinstance(raised.value, UnrecoverableError)  # BullMQ retries it
    assert temp_files(upload_dir) == []  # the download and the validated copy are both gone
    assert document_status(mongo) == {"embeddingStatus": "failed", "documentParsedStatus": False}
    assert '"error": "RuntimeError"' in caplog.text
    assert "extractor crashed" in caplog.text  # a bug: the traceback reaches the server log
    assert connections.shared()  # start and failure on the one client


def test_a_transient_app_error_is_retried_without_its_cause(settings, mongo, s3, connections, upload_dir):
    seed_document(mongo)
    s3.status = 503
    with pytest.raises(AppError) as raised:
        run(settings, FakeOpenAI())
    assert (raised.value.status_code, raised.value.code) == (500, "fetch_failed")
    assert not isinstance(raised.value, UnrecoverableError)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__  # BullMQ stores our message only
    assert document_status(mongo)["embeddingStatus"] == "failed" and temp_files(upload_dir) == []


@pytest.mark.parametrize(
    ("content", "code"),
    [(b"not a pdf", "content_type_mismatch"), (blank_pdf_bytes(), "empty_extraction")],
    ids=["refused-file", "nothing-to-extract"],
)
def test_a_refused_file_is_skipped_and_unrecoverable(settings, mongo, s3, connections, upload_dir, content, code):
    seed_document(mongo)
    s3.content = content
    with pytest.raises(UnrecoverableError, match=code) as raised:
        run(settings, FakeOpenAI())
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    assert document_status(mongo) == {"embeddingStatus": "skipped", "documentParsedStatus": False, "embeddingSkipReason": code}
    assert temp_files(upload_dir) == [] and connections.shared()


def test_a_missing_document_is_unrecoverable_and_nothing_is_written(settings, mongo, s3, connections):
    with pytest.raises(UnrecoverableError, match="document_not_found"):
        run(settings, FakeOpenAI())
    assert mongo.list_database_names() == [] and connections.shared()


def test_a_blank_image_is_skipped_without_any_vision_call(settings, mongo, s3, connections):
    seed_document(mongo)
    s3.content = flat_png((200, 200))
    image_job = job("ocr-image", PAYLOAD | {"url": f"https://bucket.{S3_HOST}/docs/blank.png"})
    fake = FakeOpenAI()
    with pytest.raises(UnrecoverableError, match="blank_image"):
        run(settings, fake, image_job, "image-ocr")
    assert fake.calls == []
    assert document_status(mongo) == {"embeddingStatus": "skipped", "documentParsedStatus": False, "embeddingSkipReason": "blank_image"}
    assert usage_rows(mongo) == []


def test_a_tenant_too_long_for_a_database_name_is_unrecoverable(settings, mongo, connections):
    with pytest.raises(UnrecoverableError, match="invalid_tenant_id"):
        run(settings, FakeOpenAI(), job(data=PAYLOAD | {"tenantId": "t" * 50}))
    assert mongo.list_database_names() == [] and connections.shared()


def test_a_database_outage_after_the_work_keeps_the_usage_in_the_fallback_file(settings, mongo, s3, connections, monkeypatch, caplog):
    seed_document(mongo)
    for name in ("commit_embeddings", "mark_failed", "insert_usage"):
        monkeypatch.setattr(PartnerTenantStore, name, down)
    with caplog.at_level(logging.ERROR), pytest.raises(ServerSelectionTimeoutError):
        run(settings, FakeOpenAI(vision(), embed_inputs, chat_response()))
    saved = [json_util.loads(line) for line in settings.usage_fallback_path.read_text(encoding="utf-8").splitlines()]
    assert sorted(row["operation"] for row in saved) == ["embedding", "summary", "vision_summary"]
    assert "could not record the job's outcome" in caplog.text
    assert document_status(mongo) == {"embeddingStatus": "processing"}  # nothing else could be written
    assert connections.shared()


# --- the job timeout ---


def test_a_job_past_its_timeout_is_marked_failed_and_its_thread_never_commits(
    settings, mongo, s3, connections, upload_dir, monkeypatch, caplog
):
    seed_document(mongo)
    slow = settings.model_copy(update={"job_timeout_s": 0.2})
    real_extract = worker.extract_partner_chunks

    def pathological(*args, **kwargs):
        time.sleep(1)  # far past the timeout; a thread cannot be interrupted
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(worker, "extract_partner_chunks", pathological)
    with caplog.at_level(logging.ERROR, logger="app.worker"), pytest.raises(UnrecoverableError, match="job_timeout") as raised:
        run(slow, FakeOpenAI(vision(), embed_inputs, chat_response()))
    # asyncio.run returns once the abandoned thread has finished: it stopped before committing.
    assert "0.2 s" in str(raised.value) and raised.value.__cause__ is None
    assert document_status(mongo) == {"embeddingStatus": "failed", "documentParsedStatus": False}
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({}) == 0
    assert sorted(row["operation"] for row in usage_rows(mongo)) == ["embedding", "summary", "vision_summary"]
    assert '"error": "job_timeout"' in caplog.text
    assert temp_files(upload_dir) == [] and connections.shared()


# --- startup: the temp-file sweep ---


def test_startup_sweeps_stale_temp_files_and_keeps_fresh_ones(settings, upload_dir):
    tmp = upload_dir / ".tmp"
    tmp.mkdir(parents=True)
    stale, fresh = tmp / "stale", tmp / "fresh"
    stale.write_bytes(b"left by a crashed run")
    fresh.write_bytes(b"another worker's running job")
    (tmp / "folder").mkdir()
    old = time.time() - settings.job_timeout_s - 60
    os.utime(stale, (old, old))
    assert worker.sweep_temp_files(upload_dir, settings.job_timeout_s) == 1
    assert sorted(path.name for path in tmp.iterdir()) == ["folder", "fresh"]
    assert worker.sweep_temp_files(upload_dir / "missing", 1) == 0


def test_a_temp_file_that_cannot_be_removed_is_logged_and_skipped(upload_dir, monkeypatch, caplog):
    tmp = upload_dir / ".tmp"
    tmp.mkdir(parents=True)
    (tmp / "locked").write_bytes(b"open on Windows")
    old = time.time() - 3600
    os.utime(tmp / "locked", (old, old))

    def locked(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(type(tmp), "unlink", locked)
    with caplog.at_level(logging.WARNING, logger="app.worker"):
        assert worker.sweep_temp_files(upload_dir, 60) == 0
    assert "Temp file locked not removed (PermissionError)" in caplog.text


# --- main: two workers, one loop, one MongoDB client, clean shutdown ---


class FakeWorker:
    made: list["FakeWorker"] = []

    def __init__(self, name, processor, opts):
        self.name, self.processor, self.opts, self.closed = name, processor, opts, False
        FakeWorker.made.append(self)

    async def close(self):
        self.closed = True


@pytest.fixture
def fakes(monkeypatch):
    """Fake workers and a stop signal that arrives at once."""
    FakeWorker.made = []
    monkeypatch.setattr(worker, "Worker", FakeWorker)
    monkeypatch.setattr(worker, "_install_signal_handlers", lambda stop: stop.set())
    return FakeWorker.made


def test_main_runs_both_queues_on_one_mongodb_client_and_closes_on_a_signal(settings, fakes, connections, upload_dir, caplog):
    stale = upload_dir / ".tmp" / "stale"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"x")
    os.utime(stale, (0, 0))
    with caplog.at_level(logging.INFO, logger="app.worker"):
        asyncio.run(worker.main(settings, openai_client=FakeOpenAI()))
    assert [(made.name, made.opts) for made in fakes] == [
        ("pdf-embedding", worker.worker_options(settings)),
        ("image-ocr", worker.worker_options(settings)),
    ]
    assert [made.processor.__name__ for made in fakes] == ["process", "process"]
    assert all(made.closed for made in fakes)
    [client] = connections.made  # made at startup for every job of both queues, closed at shutdown
    assert client.closed
    assert not stale.exists() and "Removed 1 temp file(s) left by an earlier run" in caplog.text
    assert "job timeout 300s" in caplog.text
    assert logging.getLogger("httpx").level == logging.WARNING  # its request lines carry presigned URLs


def test_a_worker_that_fails_to_close_is_logged_and_the_rest_still_close(settings, fakes, connections, monkeypatch, caplog):
    class FlakyWorker(FakeWorker):
        async def close(self):
            if self is FakeWorker.made[0]:
                raise ConnectionError("redis went away")
            self.closed = True

    monkeypatch.setattr(worker, "Worker", FlakyWorker)
    with caplog.at_level(logging.ERROR, logger="app.worker"):
        asyncio.run(worker.main(settings, openai_client=FakeOpenAI()))
    assert "A worker did not close cleanly: ConnectionError" in caplog.text
    assert fakes[1].closed and connections.made[0].closed


def test_signals_set_the_stop_event_on_loops_with_signal_handlers(monkeypatch):
    added = {}

    async def run():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: added.setdefault(sig, callback))
        worker._install_signal_handlers(stop)
        added[signal.SIGTERM]()
        return stop.is_set()

    assert asyncio.run(run()) is True
    assert set(added) == {signal.SIGINT, signal.SIGTERM}


def test_signals_fall_back_to_signal_signal_on_windows_loops(monkeypatch):
    installed = {}  # the latest handler per signal (asyncio.run installs its own SIGINT one first)
    monkeypatch.setattr(signal, "signal", lambda sig, handler: installed.__setitem__(sig, handler))

    async def run():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        def unsupported(*_args):
            raise NotImplementedError

        monkeypatch.setattr(loop, "add_signal_handler", unsupported)
        worker._install_signal_handlers(stop)
        installed[signal.SIGINT](signal.SIGINT, None)  # what Ctrl+C does
        await asyncio.wait_for(stop.wait(), timeout=1)
        return stop.is_set()

    assert asyncio.run(run()) is True
    assert set(installed) == {signal.SIGINT, signal.SIGTERM}


# --- the test producer ---


class FakeQueue:
    made: list["FakeQueue"] = []

    def __init__(self, name, opts):
        self.name, self.opts, self.added, self.closed = name, opts, [], False
        FakeQueue.made.append(self)

    async def add(self, name, data, opts):
        self.added.append((name, data, opts))
        return SimpleNamespace(id="42")

    async def close(self):
        self.closed = True


@pytest.fixture
def fake_queues():
    FakeQueue.made = []
    return FakeQueue.made


@pytest.mark.parametrize(("queue", "name"), [("pdf-embedding", "embed-pdf"), ("image-ocr", "ocr-image")])
def test_the_producer_maps_queues_to_job_names(fake_queues, monkeypatch, capsys, queue, name):
    for variable in ("REDIS_HOST", "REDIS_PORT", "BULLMQ_PREFIX"):
        monkeypatch.delenv(variable, raising=False)
    argv = ["--queue", queue, "--document-id", DOC_ID, "--url", URL, "--source", "s3", "--building", "TowerA"]
    assert enqueue_test_job.main(argv, queue_class=FakeQueue) == 0
    [made] = fake_queues
    assert (made.name, made.opts) == (queue, {"connection": {"host": "127.0.0.1", "port": 6379}, "prefix": "bull"})
    assert made.added == [(name, PAYLOAD, enqueue_test_job.JOB_OPTIONS)] and made.closed
    printed = capsys.readouterr().out
    assert f"Enqueued job 42 ({name}) on {queue} at 127.0.0.1:6379 (prefix bull)" in printed
    assert json.loads(printed.split("\n", 1)[1]) == PAYLOAD


def test_the_producer_reads_redis_from_the_environment_and_omits_a_missing_building(fake_queues, monkeypatch):
    monkeypatch.setenv("REDIS_HOST", "redis.local")
    monkeypatch.setenv("REDIS_PORT", "6380")
    monkeypatch.setenv("BULLMQ_PREFIX", "partner")
    enqueue_test_job.main(["--queue", "image-ocr", "--document-id", DOC_ID, "--url", URL], queue_class=FakeQueue)
    [made] = fake_queues
    assert made.opts == {"connection": {"host": "redis.local", "port": 6380}, "prefix": "partner"}
    assert made.added[0][1] == {"tenantId": "TAMARA", "documentId": DOC_ID, "url": URL, "source": ""}


def test_the_producer_closes_the_queue_when_adding_fails(fake_queues, monkeypatch):
    async def refuse(self, *_args):
        raise ConnectionError("no redis")

    monkeypatch.setattr(FakeQueue, "add", refuse)
    with pytest.raises(ConnectionError):
        enqueue_test_job.main(["--queue", "pdf-embedding", "--document-id", DOC_ID, "--url", URL], queue_class=FakeQueue)
    assert fake_queues[0].closed


def test_the_producer_rejects_unknown_queues(fake_queues):
    with pytest.raises(SystemExit) as exited:
        enqueue_test_job.main(["--queue", "emails", "--document-id", DOC_ID, "--url", URL], queue_class=FakeQueue)
    assert exited.value.code == 2 and fake_queues == []
