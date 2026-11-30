"""Shared dependencies: settings, MongoDB, the AI client, request id, client tag and API-key auth."""

import re
import secrets
from typing import Annotated, Any

from fastapi import Depends, Header, Request, Security
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.errors import AppError
from app.rag.openai_client import AIClient
from app.storage.mongo_store import MongoStore

CLIENT_TAG_RE = re.compile(r"[a-z0-9_-]{1,32}")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> MongoStore:
    return request.app.state.store


def get_mongo(request: Request) -> Any:
    return request.app.state.mongo


def get_ai(request: Request) -> AIClient:
    return request.app.state.ai_client


def get_request_id(request: Request) -> str:
    return request.state.request_id


def get_client_tag(x_client_tag: Annotated[str | None, Header()] = None) -> str | None:
    """Optional cost-attribution tag (X-Client-Tag); a malformed value is ignored."""
    return x_client_tag if x_client_tag and CLIENT_TAG_RE.fullmatch(x_client_tag) else None


SettingsDep = Annotated[Settings, Depends(get_settings)]
StoreDep = Annotated[MongoStore, Depends(get_store)]
MongoDep = Annotated[Any, Depends(get_mongo)]
AIDep = Annotated[AIClient, Depends(get_ai)]
RequestIdDep = Annotated[str, Depends(get_request_id)]
ClientTagDep = Annotated[str | None, Depends(get_client_tag)]


def require_ingest_key(settings: SettingsDep, api_key: Annotated[str | None, Security(api_key_header)]) -> None:
    """401 for a missing or unknown X-API-Key. Every configured key is compared, in constant time."""
    candidate = (api_key or "").encode()
    matches = [secrets.compare_digest(candidate, key.encode()) for key in settings.ingest_api_keys]
    if not api_key or not any(matches):
        raise AppError(401, "unauthorized", "Missing or invalid API key.")
