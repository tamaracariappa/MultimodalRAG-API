"""Request and response models: the API contract."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.storage.partner_store import TENANT_ID_PATTERN

ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
OBJECT_ID_PATTERN = r"^[0-9a-fA-F]{24}$"
DEFAULT_TENANT = "TAMARA"


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok"]
    mongo: Literal["ok"]
    environment: str
    version: str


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


class IngestUsage(UsageMetrics):
    """The paid calls of one ingest, in total and per operation."""

    by_operation: dict[str, UsageMetrics] = {}


class IngestUrlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=4096, description="Public https URL on S3_ALLOWED_HOSTS.")
    document_id: str = Field(pattern=OBJECT_ID_PATTERN, description="The partner document's ObjectId.")
    tenant_id: str = Field(DEFAULT_TENANT, pattern=TENANT_ID_PATTERN)
    force: bool = False
    max_vision_calls: int | None = Field(None, ge=0)


class IngestResponse(BaseModel):
    """201: the document's rows were replaced in document_vector_embeddings."""

    document_id: str
    tenant_id: str
    chunks_created: int
    counts: dict[str, Any]
    skips: dict[str, Any]
    warnings: list[str]
    usage: IngestUsage


class DocumentResponse(BaseModel):
    document_id: str
    tenant_id: str
    embedding_status: str | None
    document_parsed_status: bool | None
    embedding_skip_reason: str | None
    chunks: int


class DeleteResponse(BaseModel):
    document_id: str
    tenant_id: str
    chunks_deleted: int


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
