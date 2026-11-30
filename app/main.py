"""Application factory, middleware and error handlers.

Run: .venv\\Scripts\\python -m uvicorn app.main:create_app --factory --port 8000
A factory keeps imports side-effect free: importing this module never reads .env.
"""

import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Any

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
from app.api import documents, health, usage
from app.config import Settings
from app.errors import AppError, error_response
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
    """PLAN.md §5.1 step 0: refuse oversized bodies (400) before multipart parsing, without buffering.

    The upload route allows MAX_UPLOAD_MB + 1 MiB (multipart overhead); every other route 1 MiB.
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
            response = error_response(scope["state"]["request_id"], 400, "request_too_large", TOO_LARGE)
            await response(scope, receive, send)
            return
        received = 0

        async def receive_limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:  # no Content-Length (chunked): count and abort past the limit
                raise AppError(400, "request_too_large", TOO_LARGE)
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
    """Invalid fields, query parameters or bodies are 400, never FastAPI's default 422."""
    details = [
        {
            "field": ".".join(map(str, error["loc"][1:])) or str(error["loc"][0]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return error_response(_request_id(request), 400, "validation_error", "The request is invalid.", details)


async def _on_database_down(request: Request, exc: ConnectionFailure) -> JSONResponse:
    logger.error("MongoDB unavailable (request_id=%s): %s", _request_id(request), type(exc).__name__)
    return error_response(_request_id(request), 500, "database_unavailable", "The database is unavailable; retry shortly.")


async def _on_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Uvicorn logs the traceback; the client never sees internals.
    logger.error("Unhandled %s (request_id=%s)", type(exc).__name__, _request_id(request))
    return error_response(_request_id(request), 500, "internal_error", "An unexpected error occurred.")


def create_app(
    settings: Settings | None = None,
    *,
    mongo_client: MongoClient | None = None,
    openai_client: object | None = None,
) -> FastAPI:
    """Build the service. Uvicorn calls it without arguments (settings from .env); tests inject
    the settings, mongomock and a fake OpenAI client."""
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
        try:
            store = MongoStore(client[settings.mongodb_db])
            store.ping()  # fail fast: the service is useless without its database
            store.ensure_indexes()
            app.state.mongo = client
            app.state.store = store
            app.state.ai_client = AIClient(settings, store, openai_client)
            yield
        finally:
            if mongo_client is None:
                client.close()

    app = FastAPI(
        title="Multimodal Extraction & Embedding API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
    )
    app.state.settings = settings
    # The last middleware added runs first: the request id exists before the guard can answer 400.
    app.add_middleware(BodySizeGuard, upload_limit=(settings.max_upload_mb + 1) * MIB)
    app.add_middleware(RequestIdMiddleware)
    app.add_exception_handler(HTTPException, _on_http_error)
    app.add_exception_handler(RequestValidationError, _on_validation_error)
    app.add_exception_handler(ConnectionFailure, _on_database_down)
    app.add_exception_handler(Exception, _on_unexpected_error)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(usage.router)
    app.openapi = _without_422(app.openapi)
    return app


def _without_422(generate: Callable[[], dict[str, Any]]) -> Callable[[], dict[str, Any]]:
    """FastAPI documents a 422 on every route with parameters; this API answers 400 instead."""

    def openapi() -> dict[str, Any]:
        schema = generate()  # FastAPI caches it, so the edit below happens once
        for operations in schema["paths"].values():
            for operation in operations.values():
                operation.get("responses", {}).pop("422", None)
        return schema

    return openapi
