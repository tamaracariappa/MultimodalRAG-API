"""Health probe (no auth): MongoDB ping only."""

import pymongo
from fastapi import APIRouter
from pymongo.errors import PyMongoError

from app import __version__
from app.api.deps import SettingsDep, StoreDep
from app.errors import AppError
from app.schemas import ErrorResponse, HealthResponse

router = APIRouter(tags=["health"], responses={500: {"model": ErrorResponse}})


@router.get("/health")
def health(store: StoreDep, settings: SettingsDep) -> HealthResponse:
    """200 when MongoDB answers a ping within 2 s; otherwise the 500 error envelope."""
    try:
        with pymongo.timeout(2):
            store.ping()
    except PyMongoError as exc:
        raise AppError(500, "database_unavailable", "The database is unavailable.") from exc
    return HealthResponse(status="ok", mongo="ok", environment=settings.app_env, version=__version__)
