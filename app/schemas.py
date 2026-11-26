"""Request and response models: the API contract (PLAN.md §4)."""

from datetime import UTC, datetime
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
