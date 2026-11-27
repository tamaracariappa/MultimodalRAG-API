"""Settings from the environment and .env (PLAN.md Appendix A) and the config fingerprint (Appendix B)."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.rag.usage import Price, price_table

# Code constants that shape stored rows (Appendix B); later slices add theirs to the fingerprint.
EXTRACTOR_VERSION = "1"

# Comma-separated in the environment; at least one key per scope.
ApiKeys = Annotated[tuple[str, ...], NoDecode, Field(min_length=1, repr=False)]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """Runtime configuration. Variables for later slices may already sit in .env; they are ignored."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `NAME=` means "use the default", e.g. VISION_REASONING_EFFORT=
        extra="ignore",
        hide_input_in_errors=True,  # startup errors must never echo keys or the Mongo URI
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    ingest_api_keys: ApiKeys
    query_api_keys: ApiKeys
    enable_docs: bool = True
    log_level: str = "INFO"

    mongodb_uri: str = Field(min_length=1, repr=False)
    mongodb_db: str = "TAMARA"
    vector_index_name: str = "vector_index"

    # OpenAI (§5.6). An empty key is allowed outside prod: every OpenAI call then answers 503.
    openai_api_key: str = Field("", repr=False)
    openai_timeout_s: float = Field(120, gt=0)
    openai_max_retries: int = Field(3, ge=0)
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 1536
    vision_model: str = "gpt-6.1-terra"
    vision_detail: Literal["low", "high", "auto", "original"] = "high"
    vision_reasoning_effort: ReasoningEffort | None = None
    crag_model: str = "gpt-6-luna"
    crag_reasoning_effort: ReasoningEffort = "low"
    answer_model: str = "gpt-6-luna"
    answer_reasoning_effort: ReasoningEffort = "medium"
    openai_pricing_json: str = ""
    openai_pricing_version: str = "2026-11-26"
    usage_fallback_path: Path = Path("logs/usage_fallback.jsonl")
    max_vision_calls_per_ingest: int = Field(100, ge=1)

    upload_dir: Path = Path("uploads")
    max_upload_mb: int = Field(50, ge=1)
    max_pdf_pages: int = Field(1000, ge=1)
    max_ooxml_uncompressed_mb: int = Field(500, ge=1)
    job_ttl_days: int = Field(30, ge=1)

    @property
    def prices(self) -> dict[str, Price]:
        """USD per 1M tokens by model: the signed-off defaults plus OPENAI_PRICING_JSON (§3.6)."""
        return price_table(self.openai_pricing_json)

    @field_validator("ingest_api_keys", "query_api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(key.strip() for key in value.split(",") if key.strip())
        return value

    @field_validator("ingest_api_keys", "query_api_keys")
    @classmethod
    def _check_key_length(cls, keys: tuple[str, ...]) -> tuple[str, ...]:
        if any(len(key) < 32 for key in keys):
            raise ValueError("every API key must be at least 32 characters long")
        return keys

    @model_validator(mode="after")
    def _check_scopes_are_disjoint(self) -> "Settings":
        if set(self.ingest_api_keys) & set(self.query_api_keys):
            raise ValueError("a key must not appear in both INGEST_API_KEYS and QUERY_API_KEYS")
        return self

    @model_validator(mode="after")
    def _check_openai(self) -> "Settings":
        if self.app_env == "prod" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when APP_ENV=prod")
        configured = {self.embedding_model, self.vision_model, self.crag_model, self.answer_model}
        missing = sorted(configured - self.prices.keys())
        if missing:
            raise ValueError(f"no price for model(s) {', '.join(missing)}; add them to OPENAI_PRICING_JSON")
        return self


def config_fingerprint(settings: Settings) -> str:
    """16 hex chars over everything that shapes stored rows; a change re-ingests unchanged files."""
    payload = {
        "extractor_version": EXTRACTOR_VERSION,
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
