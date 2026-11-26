"""Health probe (no auth, PLAN.md §4.2)."""

import pymongo
from fastapi import APIRouter, Request, Response
from pymongo.errors import PyMongoError

from app import __version__
from app.api.deps import SettingsDep, StoreDep
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request, response: Response, store: StoreDep, settings: SettingsDep) -> HealthResponse:
    """200 when MongoDB answers a ping within 2 s and vector_index is READY or unknown, else 503."""
    try:
        with pymongo.timeout(2):
            store.ping()
        mongo = "ok"
    except PyMongoError:
        mongo = "error"
    vector_index = request.app.state.vector_index  # checked once at startup
    healthy = mongo == "ok" and vector_index in ("READY", "unknown")
    if not healthy:
        response.status_code = 503
        response.headers["Retry-After"] = "5"
    return HealthResponse(
        status="ok" if healthy else "degraded",
        mongo=mongo,
        vector_index=vector_index,
        environment=settings.app_env,
        version=__version__,
    )
