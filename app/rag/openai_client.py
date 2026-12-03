"""The only module that imports `openai`. Every call goes through AIClient._call, which times it,
prices it and appends exactly one api_usage row to the job's buffer, success or error."""

import logging
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, TypeVar

import openai
from bson import ObjectId
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion

from app.config import Settings
from app.errors import RateLimitExceededError, UpstreamUnavailableError
from app.rag.usage import USAGE_TOKEN_FIELDS, UsageContext, estimate_cost

logger = logging.getLogger(__name__)

T = TypeVar("T")

EMBED_BATCH = 128  # inputs per embeddings request
MAX_OUTPUT_TOKENS = {"vision_summary": 2000, "ocr": 4000}  # they include reasoning tokens
SECRET_RE = re.compile(r"sk-[A-Za-z0-9_*-]{6,}")

VISION_PROMPT = """\
Describe this figure so that it can be found by search and understood without the image.
- For diagrams, charts, schematics, or tables: name every labelled box, axis, arrow, legend entry,
  and table cell using exact printed wording; state component order, connections, key values, units, and trends.
- For photographs or real-world scenes: describe the main subject and background clearly; name and count
  distinct visible objects, vehicles, equipment, structures, and people, and transcribe any visible text,
  markings, or signs.
Only state what is visible. Never mention absent elements (do not write "no arrows, axes, or legends").
No preamble, no speculation beyond what is shown.

Text printed around the figure: {caption}"""


# Scanned PDF pages.
OCR_PROMPT = """\
Transcribe this scanned document page verbatim as Markdown.
Transcribe all printed text in reading order, keeping headings, paragraphs and lists.
Convert every table to a clean Markdown table.
Describe any embedded diagram, photo or stamp briefly, inline, as [Figure: ...].
No preamble, no summary, no commentary: output only the transcription."""

# documents.summary; the document text follows SUMMARY_PROMPT.
SUMMARY_SYSTEM = "You summarize documents clearly and concisely. Output only the summary — no preamble."
SUMMARY_PROMPT = (
    "Create a concise, information-dense summary that captures the main ideas, key points, and "
    "important keywords from the document.\n\nDocument content:\n"
)


class AIClient:
    """Embeddings, figure summaries, page OCR and document summaries. The SDK client is private and
    owns 429/5xx retries and backoff; every public method requires a keyword-only UsageContext."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        if client is None and settings.openai_api_key:
            client = openai.OpenAI(
                api_key=settings.openai_api_key,
                max_retries=settings.openai_max_retries,
                timeout=settings.openai_timeout_s,
            )
        self._client = client  # None without a key (dev/test only): every call fails
        self._settings = settings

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
        """vision_summary: a searchable description of one figure, sent as a data: URL."""
        prompt = VISION_PROMPT.format(caption=caption)
        return self._vision("vision_summary", self._settings.vision_model, prompt, image_data_url, ctx=ctx)

    def ocr_page(self, image_data_url: str, *, ctx: UsageContext) -> str:
        """ocr: a verbatim Markdown transcription of one scanned page, sent as a data: URL."""
        return self._vision("ocr", self._settings.ocr_model, OCR_PROMPT, image_data_url, ctx=ctx)

    def summarize_document(self, text: str, *, ctx: UsageContext) -> str:
        """summary: a concise summary of a whole document (Chat Completions, SUMMARY_MODEL). Text
        past SUMMARY_MAX_INPUT_CHARS is cut off."""
        settings = self._settings
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": SUMMARY_PROMPT + text[: settings.summary_max_input_chars]},
        ]
        response = self._call(
            "summary",
            settings.summary_model,
            lambda: self._client.chat.completions.create(
                model=settings.summary_model, messages=messages, temperature=settings.summary_temperature
            ),
            ctx=ctx,
            items=1,
        )
        return response.choices[0].message.content.strip()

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

    def _call(self, operation: str, model: str, fn: Callable[[], T], *, ctx: UsageContext, items: int) -> T:
        """Run one SDK call and buffer exactly one ledger row for it, success or error. A 429 the
        SDK's retries could not absorb raises RateLimitExceededError; every other failure
        UpstreamUnavailableError. Both are chained to the SDK error, if any."""
        if self._client is None:
            logger.error("OPENAI_API_KEY is not set; the %s call was not sent.", operation)
            raise UpstreamUnavailableError()
        settings = self._settings
        started, clock = datetime.now(UTC), time.perf_counter()

        def record(response: Any = None, **error: Any) -> None:
            tokens = _tokens(response)
            ctx.records.append(
                {
                    "_id": ObjectId(),  # fixed now, so a replayed fallback row is never counted twice
                    "ts": started,
                    "date": started.date().isoformat(),
                    "environment": settings.app_env,
                    "tenantId": ctx.tenant_id,
                    "documentId": ctx.document_id,
                    "job_id": ctx.job_id,
                    "client_tag": ctx.client_tag,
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
                    "openai_request_id": error.get("openai_request_id") or getattr(response, "_request_id", None),
                }
            )
            if error:
                logger.warning("OpenAI %s call failed: %s", operation, error["error_type"])

        try:
            response = fn()
        except openai.RateLimitError as exc:
            record(**_describe(exc))
            raise RateLimitExceededError() from exc
        except openai.OpenAIError as exc:
            record(**_describe(exc))
            raise UpstreamUnavailableError() from exc
        failure = _unusable(response, settings.embedding_dimensions)
        if failure:
            record(response, error_type=failure)
            raise UpstreamUnavailableError()
        record(response)
        return response


def _describe(exc: openai.OpenAIError) -> dict[str, Any]:
    """Ledger error fields for a call that raised: no usage came back, so its tokens stay zero."""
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
    if isinstance(response, ChatCompletion):
        message = response.choices[0].message if response.choices else None
        if message is not None and message.refusal:
            return "refusal"
        return None if message is not None and (message.content or "").strip() else "parse_error"
    if response.status != "completed":
        details = response.incomplete_details
        return f"{response.status}:{details.reason}" if details else str(response.status)
    parts = [part for item in response.output if item.type == "message" for part in item.content]
    if any(part.type == "refusal" for part in parts):
        return "refusal"
    return None if response.output_text.strip() else "parse_error"


def _tokens(response: Any) -> dict[str, int]:
    """Ledger token fields. Embeddings report prompt tokens only; no response means all zeros."""
    usage = getattr(response, "usage", None)
    if isinstance(response, CreateEmbeddingResponse):
        return dict.fromkeys(USAGE_TOKEN_FIELDS, 0) | {
            "input_tokens": _count(usage, "prompt_tokens"),
            "total_tokens": _count(usage, "total_tokens"),
        }
    if isinstance(response, ChatCompletion):  # cache writes cost nothing extra here: billed as input
        return dict.fromkeys(USAGE_TOKEN_FIELDS, 0) | {
            "input_tokens": _count(usage, "prompt_tokens"),
            "cached_input_tokens": _count(usage, "prompt_tokens_details", "cached_tokens"),
            "output_tokens": _count(usage, "completion_tokens"),
            "reasoning_tokens": _count(usage, "completion_tokens_details", "reasoning_tokens"),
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
