"""Settings from the environment and .env (see .env.example)."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.rag.usage import Price, price_table

# Comma-separated in the environment; at least one key.
ApiKeys = Annotated[tuple[str, ...], NoDecode, Field(min_length=1, repr=False)]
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
    ingest_api_keys: ApiKeys
    enable_docs: bool = True
    log_level: str = "INFO"

    mongodb_uri: str = Field(min_length=1, repr=False)
    mongodb_db: str = "TAMARA"

    # OpenAI. An empty key is allowed outside prod: every OpenAI call then fails with a 500.
    openai_api_key: str = Field("", repr=False)
    openai_timeout_s: float = Field(120, gt=0)
    openai_max_retries: int = Field(3, ge=0)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    vision_model: str = "gpt-6.1-terra"
    vision_detail: Literal["low", "high", "auto", "original"] = "high"
    vision_reasoning_effort: ReasoningEffort | None = None
    ocr_model: str = ""  # scanned-page transcription; empty means VISION_MODEL
    openai_pricing_json: str = ""
    openai_pricing_version: str = "2026-11-26"
    usage_fallback_path: Path = Path("logs/usage_fallback.jsonl")
    max_vision_calls_per_ingest: int = Field(100, ge=1)
    max_ocr_pages_per_ingest: int = Field(50, ge=1)
    vision_concurrency: int = Field(4, ge=1)
    pdf_find_tables: bool = True

    upload_dir: Path = Path("uploads")
    max_upload_mb: int = Field(50, ge=1)
    max_pdf_pages: int = Field(1000, ge=1)
    max_ooxml_uncompressed_mb: int = Field(500, ge=1)

    # Partner collections (app/storage/partner_store.py) and public file URLs.
    s3_allowed_hosts: str = ""  # comma-separated HTTPS hosts or host suffixes; empty refuses every URL
    partner_use_tenant_db: bool = False  # False: every partner collection stays in MONGODB_DB

    # BullMQ worker (app/worker.py): plain host and port, no TLS or password.
    redis_host: str = "127.0.0.1"
    redis_port: int = Field(6379, ge=1, le=65535)
    bullmq_prefix: str = "bull"
    bullmq_pdf_queue: str = "pdf-embedding"
    bullmq_image_queue: str = "image-ocr"
    bullmq_concurrency: int = Field(2, ge=1, le=16)
    bullmq_lock_duration_ms: int = Field(120000, ge=30000, le=600000)

    # Optional ClamAV daemon (clamd INSTREAM); an empty host turns the scan off.
    clamav_host: str = ""
    clamav_port: int = Field(3310, ge=1, le=65535)
    clamav_timeout_s: float = Field(15.0, gt=0)

    @property
    def prices(self) -> dict[str, Price]:
        """USD per 1M tokens by model: the signed-off defaults plus OPENAI_PRICING_JSON."""
        return price_table(self.openai_pricing_json)

    @field_validator("ingest_api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(key.strip() for key in value.split(",") if key.strip())
        return value

    @field_validator("ingest_api_keys")
    @classmethod
    def _check_key_length(cls, keys: tuple[str, ...]) -> tuple[str, ...]:
        if any(len(key) < 32 for key in keys):
            raise ValueError("every API key must be at least 32 characters long")
        return keys

    @model_validator(mode="after")
    def _check_openai(self) -> "Settings":
        if self.app_env == "prod" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when APP_ENV=prod")
        self.ocr_model = self.ocr_model or self.vision_model
        missing = sorted({self.embedding_model, self.vision_model, self.ocr_model} - self.prices.keys())
        if missing:
            raise ValueError(f"no price for model(s) {', '.join(missing)}; add them to OPENAI_PRICING_JSON")
        return self
