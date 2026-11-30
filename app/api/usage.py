"""GET /api/v1/usage/summary: token and cost roll-ups from the api_usage ledger (PLAN.md §4.2)."""

from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query

from app.api.deps import CLIENT_TAG_RE, StoreDep, require_any_key
from app.errors import AppError
from app.rag.usage import rollup
from app.schemas import ID_PATTERN, ErrorResponse, UsageSummary

router = APIRouter(
    prefix="/api/v1",
    tags=["usage"],
    dependencies=[Depends(require_any_key())],
    responses={status: {"model": ErrorResponse} for status in (401, 403, 422, 503)},
)

DEFAULT_DAYS = 30
MAX_SPAN_DAYS = 366


def _invalid(field: str, message: str) -> AppError:
    """A 422 shaped like FastAPI's own validation errors."""
    details = [{"field": field, "message": message, "type": "value_error"}]
    return AppError(422, "validation_error", "The request is invalid.", details=details)


@router.get("/usage/summary")
def usage_summary(
    store: StoreDep,
    start: date | None = None,
    end: date | None = None,
    project_id: Annotated[str | None, Query(pattern=ID_PATTERN)] = None,
    environment: Literal["dev", "test", "prod"] | None = None,
    operation: Literal["embedding", "vision_summary", "ocr", "crag_grade", "query_rewrite", "answer"] | None = None,
    client_tag: Annotated[str | None, Query(pattern=f"^{CLIENT_TAG_RE.pattern}$")] = None,
) -> UsageSummary:
    """Inclusive UTC days, by default the last 30 up to today. MongoDB runs one $match and one
    $group; Python rolls the groups up into totals and breakdowns."""
    end = end or datetime.now(UTC).date()
    start = start or end - timedelta(days=DEFAULT_DAYS - 1)
    if start > end:
        raise _invalid("start", "start must be on or before end.")
    if (end - start).days >= MAX_SPAN_DAYS:
        raise _invalid("end", f"The range may span at most {MAX_SPAN_DAYS} days.")
    filters = {"project_id": project_id, "environment": environment, "operation": operation, "client_tag": client_tag}
    groups = store.usage_summary_groups(start.isoformat(), end.isoformat(), filters)
    return UsageSummary(start=start, end=end, filters=filters, **rollup(groups))
