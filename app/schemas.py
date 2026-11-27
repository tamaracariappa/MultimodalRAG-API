"""Request and response models: the API contract (PLAN.md §4)."""

from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, PlainSerializer

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
JOB_ID_PATTERN = r"^[0-9a-f]{32}$"

# MongoDB returns aware UTC datetimes (tz_aware=True); the API renders them as ISO-8601 with Z.
UtcDatetime = Annotated[
    datetime,
    PlainSerializer(lambda value: value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), return_type=str),
]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    mongo: Literal["ok", "error"]
    vector_index: str
    environment: str
    version: str


class IngestAccepted(BaseModel):
    job_id: str
    source_id: str
    status: Literal["queued"] = "queued"
    poll_url: str


class IngestUnchanged(BaseModel):
    job_id: None = None
    source_id: str
    status: Literal["unchanged"] = "unchanged"


class JobFile(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    file_hash: str


class UsageMetrics(BaseModel):
    """Ledger metrics summed over a set of api_usage rows (§3.6)."""

    calls: int = 0
    errors: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_30m_tokens: int = 0
    cache_write_12h_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class JobUsage(UsageMetrics):
    """A job's paid calls, aggregated from api_usage by job_id on read (§4.2)."""

    by_operation: dict[str, UsageMetrics] = {}


class JobResponse(BaseModel):
    job_id: str
    kind: Literal["ingest", "backfill"]
    source_id: str
    project_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    stage: str | None = None
    file: JobFile
    counts: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    usage: JobUsage = JobUsage()
    created_at: UtcDatetime
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None


class DocumentResponse(BaseModel):
    source_id: str
    project_id: str
    status: Literal["queued", "processing", "ready", "failed", "deleting"]
    active_ingest_id: str | None = None
    current_job_id: str | None = None
    filename: str | None = None
    file_type: str | None = None
    size_bytes: int | None = None
    file_hash: str | None = None
    config_fingerprint: str | None = None
    counts: dict[str, Any] | None = None
    figure_skips: dict[str, Any] | None = None
    warnings: list[Any] = []
    last_error: dict[str, Any] | None = None
    created_at: UtcDatetime
    updated_at: UtcDatetime
    ingested_at: UtcDatetime | None = None


class DeleteResponse(BaseModel):
    source_id: str
    deleted: bool
    job_cancelled: bool
    chunks_deleted: int
    parents_deleted: int


class UsageBreakdown(UsageMetrics):
    key: str | None


class UsageFilters(BaseModel):
    project_id: str | None
    environment: str | None
    operation: str | None
    client_tag: str | None


class UsageSummary(BaseModel):
    """GET /api/v1/usage/summary (§4.2): inclusive UTC day range, totals and breakdowns."""

    start: date
    end: date
    filters: UsageFilters
    totals: UsageMetrics
    by_operation: list[UsageBreakdown]
    by_model: list[UsageBreakdown]
    by_environment: list[UsageBreakdown]
    by_client_tag: list[UsageBreakdown]
    by_day: list[UsageBreakdown]
