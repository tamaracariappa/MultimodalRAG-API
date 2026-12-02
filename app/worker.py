"""BullMQ worker service: .venv\\Scripts\\python -m app.worker (under pm2: ecosystem.config.cjs).

Two bullmq.Worker instances on one asyncio loop share one AIClient:

    queue BULLMQ_PDF_QUEUE   ("pdf-embedding") runs jobs named "embed-pdf"
    queue BULLMQ_IMAGE_QUEUE ("image-ocr")     runs jobs named "ocr-image"

Each job runs run_job in a thread, so the loop keeps renewing BullMQ locks, in four phases. Every
job uses the one MongoClient made at startup (mongo_client) and closed at shutdown, so no job pays
the TLS and SCRAM handshakes:

1. start: the documents row must exist and not be deleted; it is marked processing.
2. work, no database access: download and validate the file, extract it, OCR scanned pages,
   describe figures, then embed the chunks and summarise the document at the same time. Every
   OpenAI call's api_usage row is buffered in memory.
3. commit: replace the rows and mark the document done, save the summary when it passed its
   quality gate, write the buffered api_usage rows.
4. on failure: mark the document skipped (a permanent rejection: BullMQ does not retry) or failed
   (transient: BullMQ retries), and write the buffered rows. A rate limit marks nothing: the
   document gets its previous status back and BullMQ retries the job after its backoff.

A job running longer than JOB_TIMEOUT_S is marked failed and not retried. SIGINT and SIGTERM let
running jobs finish, then close both workers. Startup removes temp files a crashed run left.
"""

import asyncio
import json
import logging
import signal
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from bullmq import Job, UnrecoverableError, Worker
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.errors import AppError, RateLimitExceededError
from app.rag.openai_client import AIClient
from app.rag.partner_pipeline import PartnerChunk, document_summary, embed_partner_chunks, extract_partner_chunks
from app.rag.usage import UsageContext, save_usage, usage_block
from app.storage.partner_store import (
    OBJECT_ID_PATTERN,
    TENANT_ID_PATTERN,
    PartnerTenantStore,
    is_permanent_skip,
    mongo_client,
    tenant_db_name,
)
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


def run_job(
    payload: BullMQJobPayload, job_id: str, *, settings: Settings, ai: AIClient, mongo: Any, cancelled: threading.Event
) -> dict[str, Any]:
    """The blocking part of a job, run in a thread: phases 1-4 above, on the shared `mongo`
    client. `cancelled` is set once the job has timed out; the work then ends before committing.
    Temp files are removed by validate_url and here, on success and on error."""
    tenant_id, document_id = payload.tenantId, payload.documentId
    ctx = UsageContext(tenant_id=tenant_id, document_id=document_id, job_id=job_id, client_tag="bullmq")
    store = PartnerTenantStore(mongo, tenant_id, settings)
    previous = store.start(document_id)
    logger.info("[%s] job accepted, status=processing", document_id)
    try:
        upload = validate_url(payload.url, settings)
        logger.info("[%s] file ready (%s, %s)", document_id, upload.file_type, upload.filename)
        try:
            result = extract_partner_chunks(upload.path, upload.filename, upload.file_type, settings=settings, ai=ai, ctx=ctx)
        finally:
            upload.path.unlink(missing_ok=True)
        logger.info("[%s] extracted %s chunks", document_id, len(result.chunks))
        if not result.chunks:
            raise AppError(400, "empty_extraction", "No text, table or figure could be extracted from the file.")
        docs, summary = _embed_and_summarise(result.chunks, document_id, ai=ai, ctx=ctx)
        logger.info("[%s] embeddings generated (%s vectors)", document_id, len(docs))
        logger.info("[%s] summary %s", document_id, "skipped" if summary is None else "ready")
        if cancelled.is_set():
            raise _timed_out(settings)
        store.commit_embeddings(document_id, docs)
        summary_saved = summary is not None and _save_summary(store, document_id, summary)
        save_usage(ctx.records, store.insert_usage, settings.usage_fallback_path)
    except Exception as exc:
        _record_failure(settings, mongo, tenant_id, document_id, exc, previous, ctx.records)
        raise
    logger.info("[%s] saved to %s (done)", document_id, tenant_db_name(settings, tenant_id))
    return {
        "documentId": document_id,
        "tenantId": tenant_id,
        "chunksCreated": len(docs),
        "summarySaved": summary_saved,
        "counts": result.counts,
        "usage": usage_block(ctx.records),
    }


def _embed_and_summarise(
    chunks: list[PartnerChunk], document_id: str, *, ai: AIClient, ctx: UsageContext
) -> tuple[list[dict[str, Any]], str | None]:
    """The embedding rows and the document summary at the same time: both only read the chunks.
    Each call buffers its api_usage rows in its own context, merged into ctx.records afterwards,
    embedding first, failures included. An embedding error is raised once the summary call has
    ended too (document_summary never raises)."""
    embedding_ctx, summary_ctx = replace(ctx, records=[]), replace(ctx, records=[])
    try:
        with ThreadPoolExecutor(2, thread_name_prefix="downstream") as pool:
            embedding = pool.submit(embed_partner_chunks, chunks, document_id=document_id, ai=ai, ctx=embedding_ctx)
            summary = pool.submit(document_summary, chunks, ai=ai, ctx=summary_ctx)
            return embedding.result(), summary.result()
    finally:
        ctx.records.extend(embedding_ctx.records + summary_ctx.records)


def _save_summary(store: PartnerTenantStore, document_id: str, summary: str) -> bool:
    """Best effort: the rows are committed and the document is done whatever happens here."""
    try:
        store.save_summary(document_id, summary)
    except Exception as exc:
        logger.warning("Document %s: summary not saved (%s)", document_id, type(exc).__name__)
        return False
    return True


def _record_failure(
    settings: Settings,
    mongo: Any,
    tenant_id: str,
    document_id: str,
    exc: Exception,
    previous: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    """Phase 4, never raising: a database that is down as well must not hide the job's error;
    save_usage then appends the buffered rows to USAGE_FALLBACK_PATH. The tenant was checked when
    the job started, so building its store cannot fail here."""
    store = PartnerTenantStore(mongo, tenant_id, settings)
    try:
        if isinstance(exc, RateLimitExceededError):
            store.restore_status(document_id, previous)
        elif is_permanent_skip(exc):
            store.mark_skipped(document_id, exc.code)
        else:
            store.mark_failed(document_id)
    except Exception:
        logger.exception("Document %s: could not record the job's outcome", document_id)
    save_usage(records, store.insert_usage, settings.usage_fallback_path)


def _timed_out(settings: Settings) -> AppError:
    return AppError(500, "job_timeout", f"The job ran longer than JOB_TIMEOUT_S ({settings.job_timeout_s:g} s).")


def make_processor(
    queue: str, *, settings: Settings, ai: AIClient, mongo: Any
) -> Callable[[Job, str], Awaitable[dict[str, Any]]]:
    """The bullmq processor of one queue; its jobs use the shared `mongo` client."""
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
        cancelled = threading.Event()
        work = asyncio.to_thread(run_job, payload, str(job.id), settings=settings, ai=ai, mongo=mongo, cancelled=cancelled)
        try:
            result = await asyncio.wait_for(work, timeout=settings.job_timeout_s)
        except TimeoutError:
            # A thread cannot be killed: it stops before committing and writes its usage when it ends.
            cancelled.set()
            error = _timed_out(settings)
            _log("timeout", fields | {"error": error.code}, logging.ERROR)
            await asyncio.to_thread(_record_failure, settings, mongo, payload.tenantId, payload.documentId, error, {}, [])
            raise UnrecoverableError(f"{error.code}: {error.detail}") from None
        except AppError as exc:
            # BullMQ keeps the failure's traceback in Redis: only our own message goes there, never
            # the SDK, HTTP or database error behind it.
            _log("fail", fields | {"error": exc.code}, logging.WARNING)
            if is_permanent_skip(exc):
                raise UnrecoverableError(f"{exc.code}: {exc.detail}") from None
            raise exc from None  # transient, rate limits included: BullMQ retries after its backoff
        except Exception as exc:
            _log("fail", fields | {"error": type(exc).__name__}, logging.ERROR, exc_info=exc)  # a bug: full traceback
            raise
        _log("complete", fields | {"chunksCreated": result["chunksCreated"], "summarySaved": result["summarySaved"]})
        return result

    return process


def sweep_temp_files(upload_dir: Path, older_than_s: float) -> int:
    """Delete what a crashed run left in <upload_dir>/.tmp/ and return how many files went. Only
    files older than `older_than_s` (JOB_TIMEOUT_S): a younger one may belong to a running job of
    another worker process sharing the folder."""
    cutoff = time.time() - older_than_s
    removed = 0
    for path in (upload_dir / ".tmp").glob("*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError as exc:  # gone meanwhile, or still open on Windows
            logger.warning("Temp file %s not removed (%s)", path.name, type(exc).__name__)
    return removed


async def main(settings: Settings | None = None, *, openai_client: Any = None, stop: asyncio.Event | None = None) -> None:
    """Run both workers until SIGINT, SIGTERM or `stop`; the keyword arguments are test seams.
    One MongoClient serves every job; it is closed after the workers, once running jobs end."""
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO request lines print the presigned file URL
    removed = sweep_temp_files(settings.upload_dir, settings.job_timeout_s)
    if removed:
        logger.info("Removed %s temp file(s) left by an earlier run", removed)
    ai = AIClient(settings, openai_client)
    mongo = mongo_client(settings)
    stop = stop or asyncio.Event()
    workers: list[Worker] = []
    try:
        _install_signal_handlers(stop)
        for queue in job_names(settings):
            workers.append(Worker(queue, make_processor(queue, settings=settings, ai=ai, mongo=mongo), worker_options(settings)))
        logger.info(
            "Listening on %s at redis %s:%s (prefix %s, concurrency %s per queue, job timeout %ss)",
            ", ".join(job_names(settings)),
            settings.redis_host,
            settings.redis_port,
            settings.bullmq_prefix,
            settings.bullmq_concurrency,
            f"{settings.job_timeout_s:g}",
        )
        await stop.wait()
        logger.info("Shutting down: waiting for running jobs")
    finally:
        for outcome in await asyncio.gather(*(worker.close() for worker in workers), return_exceptions=True):
            if isinstance(outcome, BaseException):
                logger.error("A worker did not close cleanly: %s", type(outcome).__name__)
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
