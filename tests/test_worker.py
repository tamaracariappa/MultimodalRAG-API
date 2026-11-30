"""The BullMQ worker (app/worker.py) and the test producer (scripts/enqueue_test_job.py), fully
mocked: bullmq.Worker and bullmq.Queue are fakes, MongoDB is mongomock, the file server an
httpx.MockTransport and OpenAI FakeOpenAI. No Redis, no network."""

import asyncio
import json
import logging
import signal
from types import SimpleNamespace

import httpx
import mongomock
import pytest
from bullmq import UnrecoverableError
from pydantic import ValidationError
from pymongo.errors import ServerSelectionTimeoutError

from app import worker
from app.errors import AppError
from app.rag import partner_pipeline
from app.rag.openai_client import AIClient
from app.storage.mongo_store import MongoStore
from factories import DOC_ID, S3_HOST, TEST_DB, document_status, make_settings, report_pdf_bytes, seed_document, temp_files
from fake_openai import FakeOpenAI, embed_inputs, text_response
from scripts import enqueue_test_job

URL = f"https://bucket.{S3_HOST}/docs/report.pdf?X-Amz-Signature=very-secret"
PAYLOAD = {"tenantId": "TAMARA", "documentId": DOC_ID, "url": URL, "source": "s3", "building": "TowerA"}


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


def job(name="embed-pdf", data=None, job_id="7"):
    return SimpleNamespace(name=name, data=PAYLOAD if data is None else data, id=job_id)


def processor(settings, mongo, fake, queue="pdf-embedding"):
    ai = AIClient(settings, MongoStore(mongo[TEST_DB]), fake)
    return worker.make_processor(queue, settings=settings, mongo=mongo, ai=ai)


def vision():
    return text_response("A gray checkerboard.")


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
def test_a_job_name_that_does_not_match_its_queue_fails_fast(settings, mongo, queue, wrong):
    process = processor(settings, mongo, FakeOpenAI(), queue)
    with pytest.raises(ValueError, match=f"runs jobs named .* not '{wrong}'"):
        asyncio.run(process(job(wrong), "token"))


def test_bad_job_data_fails_without_touching_anything(settings, mongo):
    seed_document(mongo)
    with pytest.raises(worker.InvalidJobError):
        asyncio.run(processor(settings, mongo, FakeOpenAI())(job(data={"tenantId": "TAMARA"}), "token"))
    assert document_status(mongo) == {}


# --- processing ---


@pytest.mark.parametrize(("queue", "name"), [("pdf-embedding", "embed-pdf"), ("image-ocr", "ocr-image")])
def test_a_job_runs_the_shared_pipeline_in_a_thread(settings, mongo, s3, upload_dir, monkeypatch, caplog, queue, name):
    seed_document(mongo)
    offloaded = []
    real_to_thread = asyncio.to_thread

    async def spy(fn, /, *args, **kwargs):
        offloaded.append(fn)
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy)
    with caplog.at_level(logging.INFO, logger="app.worker"):
        result = asyncio.run(processor(settings, mongo, FakeOpenAI(vision(), embed_inputs), queue)(job(name), "token"))

    assert offloaded == [worker.run_job]
    assert (result["documentId"], result["tenantId"], result["chunksCreated"]) == (DOC_ID, "TAMARA", 5)
    assert result["counts"]["figures"]["summarized"] == 1 and result["usage"]["calls"] == 2
    json.dumps(result)  # BullMQ stores the return value as JSON
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({"documentId": DOC_ID}) == 5
    assert document_status(mongo)["embeddingStatus"] == "done"
    assert {row["job_id"] for row in mongo[TEST_DB].api_usage.find()} == {"7"}
    assert temp_files(upload_dir) == []
    events = [record.getMessage() for record in caplog.records if record.name == "app.worker"]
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
    assert "very-secret" not in caplog.text and "X-Amz" not in caplog.text


def test_a_rerun_job_replaces_the_rows(settings, mongo, s3):
    seed_document(mongo)
    # Run 1 summarises the larger figure; run 2 reads it from the cache and summarises the other.
    process = processor(settings, mongo, FakeOpenAI(vision(), embed_inputs, vision(), embed_inputs))
    first = asyncio.run(process(job(), "token"))
    again = asyncio.run(process(job(job_id="8"), "token"))  # a BullMQ retry or a re-queued file: always replace
    assert first["chunksCreated"] == again["chunksCreated"] == 5
    assert again["counts"]["figures"]["cached"] == 1
    assert mongo[TEST_DB].document_vector_embeddings.count_documents({}) == 5


def test_a_transient_failure_is_retryable_and_cleans_up(settings, mongo, s3, upload_dir, monkeypatch, caplog):
    seed_document(mongo)

    def broken(*_args, **_kwargs):
        raise RuntimeError("extractor crashed")

    monkeypatch.setattr(partner_pipeline, "extract_partner_chunks", broken)
    with caplog.at_level(logging.WARNING, logger="app.worker"), pytest.raises(RuntimeError) as raised:
        asyncio.run(processor(settings, mongo, FakeOpenAI())(job(), "token"))
    assert not isinstance(raised.value, UnrecoverableError)  # BullMQ retries it
    assert temp_files(upload_dir) == []  # the download and the validated copy are both gone
    assert document_status(mongo) == {"embeddingStatus": "failed", "documentParsedStatus": False}
    assert '"error": "RuntimeError"' in caplog.text
    assert "extractor crashed" in caplog.text  # a bug: the traceback reaches the server log


def test_a_transient_app_error_is_retried_without_its_cause(settings, mongo, s3, upload_dir):
    seed_document(mongo)
    s3.status = 503
    with pytest.raises(AppError) as raised:
        asyncio.run(processor(settings, mongo, FakeOpenAI())(job(), "token"))
    assert (raised.value.status_code, raised.value.code) == (500, "fetch_failed")
    assert not isinstance(raised.value, UnrecoverableError)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__  # BullMQ stores our message only
    assert document_status(mongo)["embeddingStatus"] == "failed" and temp_files(upload_dir) == []


@pytest.mark.parametrize(
    ("content", "seed", "code"),
    [(b"not a pdf", True, "content_type_mismatch"), (report_pdf_bytes(), False, "document_not_found")],
    ids=["refused-file", "missing-document"],
)
def test_a_permanent_failure_is_unrecoverable(settings, mongo, s3, upload_dir, content, seed, code):
    if seed:
        seed_document(mongo)
    s3.content = content
    with pytest.raises(UnrecoverableError, match=code) as raised:
        asyncio.run(processor(settings, mongo, FakeOpenAI())(job(), "token"))
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    assert temp_files(upload_dir) == []
    if seed:
        assert document_status(mongo)["embeddingSkipReason"] == code


# --- main: two workers, one loop, clean shutdown ---


class FakeWorker:
    made: list["FakeWorker"] = []

    def __init__(self, name, processor, opts):
        self.name, self.processor, self.opts, self.closed = name, processor, opts, False
        FakeWorker.made.append(self)

    async def close(self):
        self.closed = True


class RecordingMongo(mongomock.MongoClient):
    closed = False

    def __init__(self, *args, **kwargs):
        super().__init__(tz_aware=True)

    def close(self):
        RecordingMongo.closed = True


@pytest.fixture
def fakes(monkeypatch):
    """Fake workers, a recording MongoDB client and a stop signal that arrives at once."""
    FakeWorker.made, RecordingMongo.closed = [], False
    monkeypatch.setattr(worker, "Worker", FakeWorker)
    monkeypatch.setattr(worker, "MongoClient", RecordingMongo)
    monkeypatch.setattr(worker, "_install_signal_handlers", lambda stop: stop.set())
    return FakeWorker.made


def test_main_runs_both_queues_and_closes_everything_on_a_signal(settings, fakes):
    asyncio.run(worker.main(settings, openai_client=FakeOpenAI()))
    assert [(made.name, made.opts) for made in fakes] == [
        ("pdf-embedding", worker.worker_options(settings)),
        ("image-ocr", worker.worker_options(settings)),
    ]
    assert [made.processor.__name__ for made in fakes] == ["process", "process"]
    assert all(made.closed for made in fakes) and RecordingMongo.closed


def test_main_fails_fast_without_mongodb_and_still_closes_the_client(settings, fakes, monkeypatch):
    def down(_self):
        raise ServerSelectionTimeoutError("no servers available")

    monkeypatch.setattr(worker.MongoStore, "ping", down)
    with pytest.raises(ServerSelectionTimeoutError):
        asyncio.run(worker.main(settings))
    assert fakes == [] and RecordingMongo.closed


def test_a_worker_that_fails_to_close_is_logged_and_the_rest_still_close(settings, fakes, mongo, monkeypatch, caplog):
    class FlakyWorker(FakeWorker):
        async def close(self):
            if self is FakeWorker.made[0]:
                raise ConnectionError("redis went away")
            self.closed = True

    monkeypatch.setattr(worker, "Worker", FlakyWorker)
    with caplog.at_level(logging.ERROR, logger="app.worker"):
        asyncio.run(worker.main(settings, mongo_client=mongo, openai_client=FakeOpenAI()))
    assert "A worker did not close cleanly: ConnectionError" in caplog.text
    assert fakes[1].closed and not RecordingMongo.closed  # an injected client is the caller's to close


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
