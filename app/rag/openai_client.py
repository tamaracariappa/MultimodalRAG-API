"""The only module that imports `openai` (PLAN.md §5.6). Every call goes through AIClient._call,
which times it, prices it and writes exactly one api_usage row, success or error (§3.6)."""

import hashlib
import logging
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

import openai
from bson import ObjectId
from openai.types import CreateEmbeddingResponse
from openai.types.responses import ParsedResponse
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.errors import UpstreamUnavailableError
from app.rag.usage import UsageContext, estimate_cost, record_usage
from app.storage.mongo_store import USAGE_TOKEN_FIELDS, MongoStore

logger = logging.getLogger(__name__)

T = TypeVar("T")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

EMBED_BATCH = 128  # inputs per embeddings request (§5.6)
# §5.6 caps; they include reasoning tokens.
MAX_OUTPUT_TOKENS = {"vision_summary": 2000, "ocr": 4000, "crag_grade": 4000, "query_rewrite": 1000, "answer": 6000}
SECRET_RE = re.compile(r"sk-[A-Za-z0-9_*-]{6,}")

# §5.4. Slice 3 keys the figure-summary cache on its sha256 prefix (prompt_sha).
VISION_PROMPT = """\
Describe this figure so that it can be found by search and understood without the image.
Name every labelled box, axis, arrow, legend entry and table cell using the exact wording
printed in the image, and say what connects or leads to what. State the order of components
in any stack, flow or pipeline, and the key values, units and trends of any chart.
No preamble, no speculation beyond what is shown.

Text printed around the figure: {caption}"""
PROMPT_SHA = hashlib.sha256(VISION_PROMPT.encode()).hexdigest()[:8]

# Scanned PDF pages. Its sha256 prefix keys the transcription cache and the config fingerprint.
OCR_PROMPT = """\
Transcribe this scanned document page verbatim as Markdown.
Transcribe all printed text in reading order, keeping headings, paragraphs and lists.
Convert every table to a clean Markdown table.
Describe any embedded diagram, photo or stamp briefly, inline, as [Figure: ...].
No preamble, no summary, no commentary: output only the transcription."""
OCR_PROMPT_SHA = hashlib.sha256(OCR_PROMPT.encode()).hexdigest()[:8]


class Grade(BaseModel):
    ref: str = Field(description="The block label, e.g. P3.")
    score: Literal[0, 1, 2, 3]
    reason: str = Field(description="At most 20 words.")


class Grades(BaseModel):
    """crag_grade output (§5.5)."""

    grades: list[Grade]


class Rewrite(BaseModel):
    """query_rewrite output (§5.5)."""

    query: str


class Answer(BaseModel):
    """answer output (§5.5); `cited` holds evidence block numbers."""

    answer: str
    cited: list[int]
    abstained: bool


class AIClient:
    """The five OpenAI operations of §5.6 plus ocr. The SDK client is private and owns 429/5xx
    retries and backoff; every public method requires a keyword-only UsageContext."""

    def __init__(self, settings: Settings, store: MongoStore, client: Any = None) -> None:
        if client is None and settings.openai_api_key:
            client = openai.OpenAI(
                api_key=settings.openai_api_key,
                max_retries=settings.openai_max_retries,
                timeout=settings.openai_timeout_s,
            )
        self._client = client  # None without a key (dev/test only): every call answers 503
        self._settings = settings
        self._store = store

    def embed(self, texts: list[str], *, ctx: UsageContext) -> list[list[float]]:
        """One vector per text, in order; at most EMBED_BATCH texts per request (one row each)."""
        settings = self._settings
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start : start + EMBED_BATCH]
            response = self._call(
                "embedding",
                settings.embedding_model,
                lambda batch=batch: self._client.embeddings.create(
                    model=settings.embedding_model,
                    input=batch,
                    dimensions=settings.embedding_dimensions,
                    encoding_format="float",
                ),
                ctx=ctx,
                items=len(batch),
            )
            vectors += [item.embedding for item in response.data]
        return vectors

    def summarize_figure(self, image_data_url: str, caption: str, *, ctx: UsageContext) -> str:
        """vision_summary: a searchable description of one figure, sent as a data: URL (§5.4)."""
        prompt = VISION_PROMPT.format(caption=caption)
        return self._vision("vision_summary", self._settings.vision_model, prompt, image_data_url, ctx=ctx)

    def ocr_page(self, image_data_url: str, *, ctx: UsageContext) -> str:
        """ocr: a verbatim Markdown transcription of one scanned page, sent as a data: URL."""
        return self._vision("ocr", self._settings.ocr_model, OCR_PROMPT, image_data_url, ctx=ctx)

    def grade_parents(self, prompt: str, *, ctx: UsageContext, items: int) -> Grades:
        """crag_grade: one batched call scoring `items` evidence blocks (§5.5 step 3)."""
        settings = self._settings
        return self._parse(
            "crag_grade", settings.crag_model, settings.crag_reasoning_effort, prompt, Grades, ctx=ctx, items=items
        )

    def rewrite_query(self, prompt: str, *, ctx: UsageContext) -> Rewrite:
        """query_rewrite: one standalone search query (§5.5 step 4)."""
        settings = self._settings
        return self._parse(
            "query_rewrite", settings.crag_model, settings.crag_reasoning_effort, prompt, Rewrite, ctx=ctx
        )

    def generate_answer(self, prompt: str, *, ctx: UsageContext) -> Answer:
        """answer: a cited answer over numbered evidence blocks (§5.5 step 6)."""
        settings = self._settings
        return self._parse("answer", settings.answer_model, settings.answer_reasoning_effort, prompt, Answer, ctx=ctx)

    def _vision(self, operation: str, model: str, prompt: str, image_data_url: str, *, ctx: UsageContext) -> str:
        """One prompt and one image; VISION_DETAIL and VISION_REASONING_EFFORT apply to both
        image operations."""
        settings = self._settings
        effort = settings.vision_reasoning_effort
        content = [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": image_data_url, "detail": settings.vision_detail},
        ]
        response = self._call(
            operation,
            model,
            lambda: self._client.responses.create(
                model=model,
                input=[{"role": "user", "content": content}],
                store=False,
                max_output_tokens=MAX_OUTPUT_TOKENS[operation],
                **({"reasoning": {"effort": effort}} if effort else {}),
            ),
            ctx=ctx,
            items=1,
        )
        return response.output_text.strip()

    def _parse(
        self,
        operation: str,
        model: str,
        effort: str,
        prompt: str,
        schema: type[SchemaT],
        *,
        ctx: UsageContext,
        items: int = 1,
    ) -> SchemaT:
        """A Structured Outputs call; `_call` has already rejected a response without a parse."""
        response = self._call(
            operation,
            model,
            lambda: self._client.responses.parse(
                model=model,
                input=prompt,
                text_format=schema,
                reasoning={"effort": effort},
                store=False,
                max_output_tokens=MAX_OUTPUT_TOKENS[operation],
            ),
            ctx=ctx,
            items=items,
        )
        return response.output_parsed

    def _call(self, operation: str, model: str, fn: Callable[[], T], *, ctx: UsageContext, items: int) -> T:
        """Run one SDK call and write exactly one ledger row for it, success or error (§3.6).
        Failures surface as UpstreamUnavailableError (503), chained to the SDK error if any."""
        if self._client is None:
            logger.error("OPENAI_API_KEY is not set; the %s call was not sent.", operation)
            raise UpstreamUnavailableError()
        settings = self._settings
        started, clock = datetime.now(UTC), time.perf_counter()

        def log(response: Any = None, **error: Any) -> None:
            tokens = _tokens(response)
            record = {
                "_id": ObjectId(),  # fixed before the insert, so a replayed fallback row is never counted twice
                "ts": started,
                "day": started.date().isoformat(),
                "environment": settings.app_env,
                "operation": operation,
                "model": model,
                "model_snapshot": getattr(response, "model", None),
                "status": "error" if error else "success",
                "error_type": error.get("error_type"),
                "http_status": error.get("http_status"),
                "error_message": error.get("error_message"),
                **tokens,
                "items": items,
                "estimated_cost_usd": estimate_cost(tokens, settings.prices[model]),
                "pricing_version": settings.openai_pricing_version,
                "latency_ms": round((time.perf_counter() - clock) * 1000),
                "project_id": ctx.project_id,
                "source_id": ctx.source_id,
                "request_id": ctx.request_id,
                "job_id": ctx.job_id,
                "client_tag": ctx.client_tag,
                "openai_request_id": error.get("openai_request_id") or getattr(response, "_request_id", None),
            }
            if error:
                logger.warning("OpenAI %s call failed: %s", operation, error["error_type"])
            record_usage(record, self._store.insert_usage, settings.usage_fallback_path)
            ctx.records.append(record)

        try:
            response = fn()
        except (openai.OpenAIError, ValidationError) as exc:
            log(**_describe(exc))
            raise UpstreamUnavailableError() from exc
        failure = _unusable(response, settings.embedding_dimensions)
        if failure:
            log(response, error_type=failure)
            raise UpstreamUnavailableError()
        log(response)
        return response


def _describe(exc: Exception) -> dict[str, Any]:
    """Ledger error fields for a call that raised: no usage came back, so its tokens stay zero."""
    if isinstance(exc, ValidationError):
        # ponytail: responses.parse validates the structured output itself and raises before the
        # usage is visible (e.g. JSON cut off by max_output_tokens), so this paid call is logged with
        # zero tokens. Upgrade path: responses.with_raw_response, if such rows appear in the ledger.
        return {"error_type": "parse_error", "error_message": "Structured output failed schema validation."}
    body = getattr(exc, "body", None)
    message = body.get("message") if isinstance(body, dict) else None
    return {
        "error_type": type(exc).__name__,
        "http_status": getattr(exc, "status_code", None),
        "error_message": SECRET_RE.sub("sk-[redacted]", " ".join(str(message or exc).split()))[:300],
        "openai_request_id": getattr(exc, "request_id", None),
    }


def _unusable(response: Any, dimensions: int) -> str | None:
    """Why a billed response cannot be used, as a ledger error_type; None when it is usable."""
    if isinstance(response, CreateEmbeddingResponse):
        return None if all(len(item.embedding) == dimensions for item in response.data) else "dimension_mismatch"
    if response.status != "completed":
        details = response.incomplete_details
        return f"{response.status}:{details.reason}" if details else str(response.status)
    parts = [part for item in response.output if item.type == "message" for part in item.content]
    if any(part.type == "refusal" for part in parts):
        return "refusal"
    if isinstance(response, ParsedResponse):
        return None if response.output_parsed is not None else "parse_error"
    return None if response.output_text.strip() else "parse_error"


def _tokens(response: Any) -> dict[str, int]:
    """§3.6 token fields. Embeddings report prompt tokens only; no response means all zeros."""
    usage = getattr(response, "usage", None)
    if isinstance(response, CreateEmbeddingResponse):
        return dict.fromkeys(USAGE_TOKEN_FIELDS, 0) | {
            "input_tokens": _count(usage, "prompt_tokens"),
            "total_tokens": _count(usage, "total_tokens"),
        }
    return {
        "input_tokens": _count(usage, "input_tokens"),
        "cached_input_tokens": _count(usage, "input_tokens_details", "cached_tokens"),
        "cache_write_tokens": _count(usage, "input_tokens_details", "cache_write_tokens"),
        "cache_write_30m_tokens": _count(usage, "input_tokens_details", "cache_write_tokens_details", "ttl_30m_tokens"),
        "cache_write_12h_tokens": _count(usage, "input_tokens_details", "cache_write_tokens_details", "ttl_12h_tokens"),
        "output_tokens": _count(usage, "output_tokens"),
        "reasoning_tokens": _count(usage, "output_tokens_details", "reasoning_tokens"),
        "total_tokens": _count(usage, "total_tokens"),
    }


def _count(obj: Any, *path: str) -> int:
    """A usage counter, or 0 when any level is absent (no usage at all, or no TTL split)."""
    for name in path:
        obj = getattr(obj, name, None)
    return obj or 0
