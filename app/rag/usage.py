"""The api_usage ledger: attribution, prices, cost, persistence and the per-job `usage` block.

Every OpenAI call appends one row to its job's UsageContext.records, the job's in-memory buffer.
The worker writes the buffer to DOCUMENTATION_<tenantId>.api_usage once, when the job commits or
fails, and appends it to USAGE_FALLBACK_PATH when MongoDB refuses; a ledger outage never fails a
job.
"""

import logging
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bson import json_util
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, TypeAdapter, model_validator

logger = logging.getLogger(__name__)

# Ledger counters, summed by usage_block together with estimated_cost_usd.
USAGE_TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "cache_write_30m_tokens",
    "cache_write_12h_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)

_fallback_lock = threading.Lock()


@dataclass(frozen=True)
class UsageContext:
    """Attribution stamped on every paid call: the job's tenant, document and BullMQ job id.
    `records` buffers the job's api_usage rows until the worker writes them."""

    tenant_id: str | None = None
    document_id: str | None = None
    job_id: str | None = None
    client_tag: str | None = None
    records: list[dict[str, Any]] = field(default_factory=list, compare=False, repr=False)


class Price(BaseModel):
    """USD per 1M tokens for one model. Omitted cache-write rates default to 1.25x (30-minute TTL)
    and 2.5x (12-hour TTL) the input rate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: NonNegativeFloat
    cached_input: NonNegativeFloat
    cache_write_30m: NonNegativeFloat
    cache_write_12h: NonNegativeFloat
    output: NonNegativeFloat

    @model_validator(mode="before")
    @classmethod
    def _default_cache_writes(cls, rates: Any) -> Any:
        if isinstance(rates, dict) and isinstance(rates.get("input"), int | float):
            return {"cache_write_30m": 1.25 * rates["input"], "cache_write_12h": 2.5 * rates["input"], **rates}
        return rates  # field validation reports what is missing or malformed


# Signed off 2026-11-26; gpt-4o-mini (documents.summary) at OpenAI's list price.
DEFAULT_PRICES = {
    "gpt-6.1-terra": Price(input=1.00, cached_input=0.05, cache_write_30m=1.25, cache_write_12h=2.50, output=5.00),
    "gpt-6-luna": Price(input=0.10, cached_input=0.01, cache_write_30m=0.125, cache_write_12h=0.25, output=0.50),
    "gpt-4o-mini": Price(input=0.15, cached_input=0.075, output=0.60),
    "text-embedding-3-large": Price(input=0.13, cached_input=0, output=0),
    "text-embedding-3-small": Price(input=0.02, cached_input=0, output=0),
}
_PRICE_OVERRIDES = TypeAdapter(dict[str, Price])


def price_table(overrides_json: str = "") -> dict[str, Price]:
    """The defaults, with each OPENAI_PRICING_JSON entry replacing that model's prices."""
    return DEFAULT_PRICES | _PRICE_OVERRIDES.validate_json(overrides_json or "{}")


def estimate_cost(tokens: Mapping[str, int], price: Price) -> float:
    """Cached reads and cache writes are disjoint parts of input_tokens; cache writes without a
    TTL split are priced at the 30-minute rate; reasoning_tokens are already inside output_tokens
    and are never billed again."""
    written_30m = tokens["cache_write_30m_tokens"]
    written_12h = tokens["cache_write_12h_tokens"]
    unattributed = max(tokens["cache_write_tokens"] - written_30m - written_12h, 0)
    uncached = max(tokens["input_tokens"] - tokens["cached_input_tokens"] - tokens["cache_write_tokens"], 0)
    micro_usd = (
        uncached * price.input
        + tokens["cached_input_tokens"] * price.cached_input
        + (written_30m + unattributed) * price.cache_write_30m
        + written_12h * price.cache_write_12h
        + tokens["output_tokens"] * price.output
    )
    return round(micro_usd / 1_000_000, 8)


def save_usage(records: list[dict[str, Any]], insert_many: Callable[[list[dict[str, Any]]], object], fallback_path: Path) -> None:
    """Write a job's buffered rows in one insert_many, never raising. Rows MongoDB refuses are
    appended to the JSONL fallback; replay it with `mongoimport --db DOCUMENTATION_<tenantId>
    --collection api_usage --file <fallback_path>`. Every row's _id is fixed when it is recorded,
    so a row that did reach MongoDB is never counted twice."""
    if not records:
        return
    try:
        insert_many(records)
        return
    except Exception as exc:
        logger.error("api_usage insert failed (%s); appending %d rows to %s", type(exc).__name__, len(records), fallback_path)
    append_fallback(records, fallback_path)


def append_fallback(records: list[dict[str, Any]], fallback_path: Path) -> None:
    """Append rows to the JSONL fallback as Extended JSON (what mongoimport reads); never raises."""
    if not records:
        return
    lines = "".join(json_util.dumps(record) + "\n" for record in records)
    try:
        fallback_path.parent.mkdir(parents=True, exist_ok=True)
        with _fallback_lock, fallback_path.open("a", encoding="utf-8") as file:
            file.write(lines)
    except OSError:
        logger.exception("api_usage fallback write failed; the rows survive only in this log: %s", lines)


def usage_block(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """One job's rows summed: calls, errors, tokens and cost, in total and per operation."""
    totals: Counter[str] = Counter()
    by_operation: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in records:
        metrics = Counter({"calls": 1, "errors": int(row["status"] == "error")})
        metrics.update({name: row[name] for name in (*USAGE_TOKEN_FIELDS, "estimated_cost_usd")})
        totals.update(metrics)
        by_operation[row["operation"]].update(metrics)
    return {**_rounded(totals), "by_operation": {name: _rounded(metrics) for name, metrics in by_operation.items()}}


def _rounded(metrics: Counter[str]) -> dict[str, Any]:
    return {**metrics, "estimated_cost_usd": round(metrics["estimated_cost_usd"], 8)}
