"""Shared dependencies: settings, store, request id, client tag and scoped API-key auth (PLAN.md §4.1)."""

import re
import secrets
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Header, Request, Security
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.errors import AppError
from app.rag.ingest import JobRunner
from app.storage.mongo_store import MongoStore

CLIENT_TAG_RE = re.compile(r"[a-z0-9_-]{1,32}")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> MongoStore:
    return request.app.state.store


def get_jobs(request: Request) -> JobRunner:
    return request.app.state.jobs


def get_request_id(request: Request) -> str:
    return request.state.request_id


def get_client_tag(x_client_tag: Annotated[str | None, Header()] = None) -> str | None:
    """Optional cost-attribution tag (X-Client-Tag); a malformed value is ignored."""
    return x_client_tag if x_client_tag and CLIENT_TAG_RE.fullmatch(x_client_tag) else None


SettingsDep = Annotated[Settings, Depends(get_settings)]
StoreDep = Annotated[MongoStore, Depends(get_store)]
JobsDep = Annotated[JobRunner, Depends(get_jobs)]
RequestIdDep = Annotated[str, Depends(get_request_id)]
ClientTagDep = Annotated[str | None, Depends(get_client_tag)]


def key_scope(api_key: str | None, settings: Settings) -> str | None:
    """The scope that owns this key, or None. Every configured key is compared in constant time."""
    if not api_key:
        return None
    candidate = api_key.encode()
    scope = None
    for name, keys in (("ingest", settings.ingest_api_keys), ("query", settings.query_api_keys)):
        for key in keys:
            if secrets.compare_digest(candidate, key.encode()):
                scope = name
    return scope


def require_scope(*allowed: str) -> Callable[..., str]:
    """Dependency factory: 401 for a missing or unknown key, 403 when its scope is not allowed here."""

    def check_api_key(
        settings: SettingsDep,
        api_key: Annotated[str | None, Security(api_key_header)],
    ) -> str:
        scope = key_scope(api_key, settings)
        if scope is None:
            raise AppError(401, "unauthorized", "Missing or invalid API key.")
        if scope not in allowed:
            raise AppError(403, "insufficient_scope", "This API key is not allowed to call this endpoint.")
        return scope

    return check_api_key


def require_any_key() -> Callable[..., str]:
    """Shared read routes (figures, usage summary) accept a key of either scope."""
    return require_scope("ingest", "query")
