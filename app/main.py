"""Application factory, middleware and error handlers.

Run (always one process): .venv\\Scripts\\python -m uvicorn app.main:create_app --factory --port 8000
A factory keeps imports side-effect free: importing this module never reads .env.
"""

import logging
import re
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from http import HTTPStatus

import certifi
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import __version__
from app.api import documents, figures, health, usage
from app.config import Settings
from app.errors import AppError, error_response
from app.rag.ingest import JobRunner
from app.rag.openai_client import AIClient
from app.storage.mongo_store import MongoStore

logger = logging.getLogger(__name__)

MIB = 1024 * 1024
INGEST_PATH = "/api/v1/documents/ingest"
REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,64}")
TOO_LARGE = "The request body is too large."


class RequestIdMiddleware:
    """Echo a well-formed X-Request-ID or generate one; expose it on request.state and every response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = Headers(scope=scope).get("x-request-id", "")
        request_id = incoming if REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        await self.app(scope, receive, send_with_id)


class BodySizeGuard:
    """PLAN.md §5.1 step 0: refuse oversized bodies before multipart parsing, without buffering.

    The ingest route allows MAX_UPLOAD_MB + 1 MiB (multipart overhead); every other route 1 MiB.
    """

    def __init__(self, app: ASGIApp, upload_limit: int) -> None:
        self.app = app
        self.upload_limit = upload_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.upload_limit if scope["path"] == INGEST_PATH else MIB
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and int(declared) > limit:
            response = error_response(scope["state"]["request_id"], 413, "request_too_large", TOO_LARGE)
            await response(scope, receive, send)
            return
        received = 0

        async def receive_limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:  # no Content-Length (chunked): count and abort past the limit
                raise AppError(413, "request_too_large", TOO_LARGE)
            return message

        await self.app(scope, receive_limited, send)


def _request_id(request: Request) -> str:
    return request.state.request_id


async def _on_http_error(request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc, AppError):
        return error_response(_request_id(request), exc.status_code, exc.code, exc.detail, exc.details, exc.headers)
    # Framework errors (unknown route, wrong method, unparsable body): code from the status phrase.
    code = HTTPStatus(exc.status_code).phrase.lower().replace(" ", "_")
    return error_response(_request_id(request), exc.status_code, code, str(exc.detail), headers=exc.headers)


async def _on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        {
            "field": ".".join(map(str, error["loc"][1:])) or str(error["loc"][0]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return error_response(_request_id(request), 422, "validation_error", "The request is invalid.", details)


async def _on_database_down(request: Request, exc: ConnectionFailure) -> JSONResponse:
    logger.error("MongoDB unavailable (request_id=%s): %s", _request_id(request), type(exc).__name__)
    return error_response(
        _request_id(request),
        503,
        "database_unavailable",
        "The database is unavailable; retry shortly.",
        headers={"Retry-After": "5"},
    )


async def _on_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Uvicorn logs the traceback; the client never sees internals.
    logger.error("Unhandled %s (request_id=%s)", type(exc).__name__, _request_id(request))
    return error_response(_request_id(request), 500, "internal_error", "An unexpected error occurred.")


def create_app(
    settings: Settings | None = None,
    *,
    mongo_client: MongoClient | None = None,
    openai_client: object | None = None,
    executor: Executor | None = None,
) -> FastAPI:
    """Build the service. Uvicorn calls it without arguments (settings from .env); tests inject
    the settings, mongomock, a fake OpenAI client and an executor that runs jobs inline."""
    settings = settings or Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = mongo_client
        if client is None:
            client = MongoClient(
                settings.mongodb_uri,
                tlsCAFile=certifi.where(),
                serverSelectionTimeoutMS=5000,
                appname="multimodal-rag-api",
                tz_aware=True,
            )
        # A1: a bounded pool of ingest workers, owned here; PyMuPDF work inside it is serialised
        # by MUPDF_LOCK (one process, §7 Q6).
        pool = executor or ThreadPoolExecutor(max_workers=settings.ingest_workers, thread_name_prefix="ingest")
        try:
            store = MongoStore(client[settings.mongodb_db])
            store.ping()  # fail fast: the service is useless without its database
            store.ensure_indexes(settings.job_ttl_days)
            app.state.store = store
            app.state.ai_client = AIClient(settings, store, openai_client)
            app.state.vector_index = store.vector_index_state(
                settings.vector_index_name, settings.embedding_dimensions
            )
            app.state.jobs = JobRunner(settings, store, app.state.ai_client, pool)
            app.state.jobs.recover()  # §3.8 F: before the first request
            yield
        finally:
            if executor is None:
                # Running jobs finish; jobs still waiting stay queued in MongoDB for the next start.
                pool.shutdown(cancel_futures=True)
            if mongo_client is None:
                client.close()

    app = FastAPI(
        title="Multimodal RAG API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
    )
    app.state.settings = settings
    app.state.figure_cache = figures.FigureCache(settings.figure_cache_items)
    # The last middleware added runs first: the request id exists before the guard can answer 413.
    app.add_middleware(BodySizeGuard, upload_limit=(settings.max_upload_mb + 1) * MIB)
    app.add_middleware(RequestIdMiddleware)
    app.add_exception_handler(HTTPException, _on_http_error)
    app.add_exception_handler(RequestValidationError, _on_validation_error)
    app.add_exception_handler(ConnectionFailure, _on_database_down)
    app.add_exception_handler(Exception, _on_unexpected_error)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(figures.router)
    app.include_router(usage.router)
    return app
