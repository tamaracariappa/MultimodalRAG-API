"""Settings from the environment and .env (PLAN.md Appendix A) and the config fingerprint (Appendix B)."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Code constants that shape stored rows (Appendix B); later slices add theirs to the fingerprint.
EXTRACTOR_VERSION = "1"

# Comma-separated in the environment; at least one key per scope.
ApiKeys = Annotated[tuple[str, ...], NoDecode, Field(min_length=1, repr=False)]


class Settings(BaseSettings):
    """Runtime configuration. Variables for later slices may already sit in .env; they are ignored."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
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

    openai_api_key: str = Field("", repr=False)  # required from Slice 2 (AIClient)
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 1536
    max_vision_calls_per_ingest: int = Field(100, ge=1)

    upload_dir: Path = Path("uploads")
    max_upload_mb: int = Field(50, ge=1)
    max_pdf_pages: int = Field(1000, ge=1)
    max_ooxml_uncompressed_mb: int = Field(500, ge=1)
    job_ttl_days: int = Field(30, ge=1)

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


def config_fingerprint(settings: Settings) -> str:
    """16 hex chars over everything that shapes stored rows; a change re-ingests unchanged files."""
    payload = {
        "extractor_version": EXTRACTOR_VERSION,
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
