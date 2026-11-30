"""BullMQ worker: .venv\\Scripts\\python -m app.worker

Two bullmq.Worker instances on one asyncio loop share one MongoDB client and one AIClient:

    queue BULLMQ_PDF_QUEUE   ("pdf-embedding") runs jobs named "embed-pdf"
    queue BULLMQ_IMAGE_QUEUE ("image-ocr")     runs jobs named "ocr-image"

Each job runs the HTTP routes' ingest path (app.rag.partner_pipeline.ingest_document) in a
thread, so the loop keeps renewing BullMQ locks, and always replaces the document's rows. A job
that can never succeed (wrong name, bad data, a refused file or URL, a missing document) fails
without retries (UnrecoverableError); anything else fails for BullMQ to retry. SIGINT and
SIGTERM let running jobs finish, then close both workers and the MongoDB client.
"""

import asyncio
import json
import logging
import signal
from collections.abc import Awaitable, Callable
from typing import Any

import certifi
from bullmq import Job, UnrecoverableError, Worker
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pymongo import MongoClient

from app.config import Settings
from app.errors import AppError
from app.rag.openai_client import AIClient
from app.rag.partner_pipeline import ingest_document, tenant_store
from app.rag.usage import UsageContext
from app.schemas import OBJECT_ID_PATTERN
from app.storage.mongo_store import MongoStore
from app.storage.partner_store import TENANT_ID_PATTERN, is_permanent_skip
from app.validation.uploads import validate_url

logger = logging.getLogger("app.worker")  # also when run as __main__


class BullMQJobPayload(BaseModel):
    """job.data as the partner's producer sends it; unknown fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    tenantId: str = Field(pattern=TENANT_ID_PATTERN)
    documentId: str = Field(pattern=OBJECT_ID_PATTERN)
    url: str = Field(min_length=1)
    building: Any = None
    source: str = ""


class InvalidJobError(UnrecoverableError, ValueError):
    """A job this worker can never run: a ValueError for callers, unrecoverable for BullMQ."""


def job_names(settings: Settings) -> dict[str, str]:
    """Queue name -> the one job name it carries."""
    return {settings.bullmq_pdf_queue: "embed-pdf", settings.bullmq_image_queue: "ocr-image"}


def worker_options(settings: Settings) -> dict[str, Any]:
    """Plain host and port (no TLS, cluster or password), as the partner's Redis runs."""
    return {
        "connection": {"host": settings.redis_host, "port": settings.redis_port},
        "prefix": settings.bullmq_prefix,
        "concurrency": settings.bullmq_concurrency,
        "lockDuration": settings.bullmq_lock_duration_ms,
    }


def parse_payload(data: Any) -> BullMQJobPayload:
    """Validate job.data. The error names the bad fields only, never their values: a presigned
    URL must not end up in Redis or the logs."""
    try:
        return BullMQJobPayload.model_validate(data)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, error["loc"])) or "data" for error in exc.errors())
        # from None: BullMQ stores the traceback, and pydantic's text quotes the input values.
        raise InvalidJobError(f"Invalid job data: {fields}.") from None


def run_job(payload: BullMQJobPayload, job_id: str, *, settings: Settings, mongo: Any, ai: AIClient) -> dict[str, Any]:
    """The blocking part of a job, run in a thread: download and validate the file, extract,
    embed and replace the document's rows. Temp files are removed by validate_url and
    ingest_document, on success and on error."""
    store = tenant_store(mongo, payload.tenantId, settings)
    ctx = UsageContext(project_id=payload.tenantId, source_id=payload.documentId, job_id=job_id, client_tag="bullmq")
    summary = ingest_document(
        lambda: validate_url(payload.url, settings),
        document_id=payload.documentId,
        store=store,
        ai=ai,
        settings=settings,
        ctx=ctx,
    )
    return {
        "documentId": summary.document_id,
        "tenantId": summary.tenant_id,
        "chunksCreated": summary.chunks_created,
        "counts": summary.counts,
        "usage": summary.usage,
    }


def make_processor(
    queue: str, *, settings: Settings, mongo: Any, ai: AIClient
) -> Callable[[Job, str], Awaitable[dict[str, Any]]]:
    """The bullmq processor of one queue."""
    expected = job_names(settings)[queue]

    async def process(job: Job, token: str) -> dict[str, Any]:
        if job.name != expected:
            raise InvalidJobError(f"Queue {queue!r} runs jobs named {expected!r}, not {job.name!r}.")
        payload = parse_payload(job.data)
        fields = {
            "queue": queue,
            "job_id": job.id,
            "job_name": job.name,
            "tenantId": payload.tenantId,
            "documentId": payload.documentId,
            "source": payload.source,
            "building": payload.building is not None,
        }
        _log("start", fields)
        try:
            result = await asyncio.to_thread(run_job, payload, str(job.id), settings=settings, mongo=mongo, ai=ai)
        except AppError as exc:
            # BullMQ keeps the failure's traceback in Redis: only our own message goes there, never
            # the SDK, HTTP or database error behind it (the api_usage ledger has those, redacted).
            _log("fail", fields | {"error": exc.code}, logging.WARNING)
            if is_permanent_skip(exc):
                raise UnrecoverableError(f"{exc.code}: {exc.detail}") from None
            raise exc from None
        except Exception as exc:
            _log("fail", fields | {"error": type(exc).__name__}, logging.ERROR, exc_info=exc)  # a bug: full traceback
            raise
        _log("complete", fields | {"chunksCreated": result["chunksCreated"]})
        return result

    return process


async def main(
    settings: Settings | None = None,
    *,
    mongo_client: Any = None,
    openai_client: Any = None,
    stop: asyncio.Event | None = None,
) -> None:
    """Run both workers until SIGINT, SIGTERM or `stop`; the keyword arguments are test seams."""
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    mongo = mongo_client or MongoClient(
        settings.mongodb_uri,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=5000,
        appname="multimodal-rag-worker",
        tz_aware=True,
    )
    stop = stop or asyncio.Event()
    workers: list[Worker] = []
    try:
        ledger = MongoStore(mongo[settings.mongodb_db])
        ledger.ping()  # fail fast: without MongoDB every job would fail
        ai = AIClient(settings, ledger, openai_client)
        _install_signal_handlers(stop)
        options = worker_options(settings)
        workers = [Worker(queue, make_processor(queue, settings=settings, mongo=mongo, ai=ai), options) for queue in job_names(settings)]
        logger.info(
            "Listening on %s at redis %s:%s (prefix %s, concurrency %s per queue)",
            ", ".join(job_names(settings)),
            settings.redis_host,
            settings.redis_port,
            settings.bullmq_prefix,
            settings.bullmq_concurrency,
        )
        await stop.wait()
        logger.info("Shutting down: waiting for running jobs")
    finally:
        for outcome in await asyncio.gather(*(worker.close() for worker in workers), return_exceptions=True):
            if isinstance(outcome, BaseException):
                logger.error("A worker did not close cleanly: %s", type(outcome).__name__)
        if mongo_client is None:
            mongo.close()


def _install_signal_handlers(stop: asyncio.Event) -> None:
    """SIGINT and SIGTERM set `stop`. Windows event loops have no signal handlers: signal.signal."""
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))


def _log(event: str, fields: dict[str, Any], level: int = logging.INFO, exc_info: BaseException | None = None) -> None:
    """One JSON line per job event; never the URL."""
    logger.log(level, "job %s %s", event, json.dumps(fields, default=str), exc_info=exc_info)


if __name__ == "__main__":
    asyncio.run(main())
