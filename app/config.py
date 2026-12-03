"""Settings from the environment and .env (see .env.example)."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.rag.usage import Price, price_table

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """Runtime configuration. Unknown variables (for example from an older .env) are ignored."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `NAME=` means "use the default", e.g. VISION_REASONING_EFFORT=
        extra="ignore",
        hide_input_in_errors=True,  # startup errors must never echo keys or the Mongo URI
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # One shared cluster; each tenant's collections live in <TENANT_DB_PREFIX><tenantId>.
    mongodb_uri: str = Field(min_length=1, repr=False)
    tenant_db_prefix: str = "DOCUMENTATION_"

    # OpenAI. An empty key is allowed outside prod: every OpenAI call then fails (job retried).
    openai_api_key: str = Field("", repr=False)
    openai_timeout_s: float = Field(120, gt=0)
    openai_max_retries: int = Field(3, ge=0)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    vision_model: str = "gpt-6.1-terra"
    vision_detail: Literal["low", "high", "auto", "original"] = "high"
    vision_reasoning_effort: ReasoningEffort | None = "minimal"
    ocr_model: str = ""  # scanned-page transcription; empty means VISION_MODEL
    summary_model: str = "gpt-4o-mini"  # documents.summary
    summary_temperature: float = Field(0.3, ge=0.0, le=2.0)
    summary_max_input_chars: int = Field(32000, ge=1000)
    openai_pricing_json: str = ""
    openai_pricing_version: str = "2026-11-26"
    usage_fallback_path: Path = Path("logs/usage_fallback.jsonl")
    max_vision_calls_per_ingest: int = Field(100, ge=1)
    max_ocr_pages_per_ingest: int = Field(50, ge=1)
    vision_concurrency: int = Field(8, ge=1)  # vision calls in flight per job (I/O-bound)
    pdf_find_tables: bool = True
    max_csv_rows: int = Field(2000, ge=1)  # data rows read from a .csv; the rest is left with a warning
    max_csv_chunks: int = Field(200, ge=1)  # chunks kept from a .csv

    upload_dir: Path = Path("uploads")
    max_upload_mb: int = Field(50, ge=1)
    max_pdf_pages: int = Field(1000, ge=1)
    max_ooxml_uncompressed_mb: int = Field(500, ge=1)
    s3_allowed_hosts: str = ""  # comma-separated HTTPS hosts or host suffixes; empty refuses every URL

    # BullMQ worker (app/worker.py): plain host and port, no TLS or password.
    redis_host: str = "127.0.0.1"
    redis_port: int = Field(6379, ge=1, le=65535)
    bullmq_prefix: str = "bull"
    bullmq_pdf_queue: str = "pdf-embedding"
    bullmq_image_queue: str = "image-ocr"
    # 1: MUPDF_LOCK serialises PDF work within a process anyway; scale with pm2 instances.
    bullmq_concurrency: int = Field(1, ge=1, le=16)
    bullmq_lock_duration_ms: int = Field(120000, ge=30000, le=600000)
    job_timeout_s: float = Field(300.0, gt=0)

    # Optional ClamAV daemon (clamd INSTREAM); an empty host turns the scan off.
    clamav_host: str = ""
    clamav_port: int = Field(3310, ge=1, le=65535)
    clamav_timeout_s: float = Field(15.0, gt=0)

    @property
    def prices(self) -> dict[str, Price]:
        """USD per 1M tokens by model: the signed-off defaults plus OPENAI_PRICING_JSON."""
        return price_table(self.openai_pricing_json)

    @model_validator(mode="after")
    def _check_openai(self) -> "Settings":
        if self.app_env == "prod" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when APP_ENV=prod")
        self.ocr_model = self.ocr_model or self.vision_model
        models = {self.embedding_model, self.vision_model, self.ocr_model, self.summary_model}
        missing = sorted(models - self.prices.keys())
        if missing:
            raise ValueError(f"no price for model(s) {', '.join(missing)}; add them to OPENAI_PRICING_JSON")
        return self
