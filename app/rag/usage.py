"""The compulsory usage ledger (PLAN.md §3.6): attribution, prices, cost, the JSONL fallback and
the roll-ups behind GET /usage/summary and the per-ingest `usage` block."""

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

# The by_* breakdowns of the summary; every ledger group is additionally keyed by `status`.
BREAKDOWNS = ("operation", "model", "environment", "client_tag", "day")
# §3.6 ledger counters, summed by every usage roll-up together with estimated_cost_usd.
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
    """Attribution stamped on every paid call (§3.6): project_id is the tenant, source_id the
    document, job_id the BullMQ job. `records` collects the rows one ingest writes, for its
    `usage` block."""

    project_id: str | None = None
    source_id: str | None = None
    request_id: str | None = None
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


# Signed off 2026-11-26 (§3.6, §7 Q1).
DEFAULT_PRICES = {
    "gpt-6.1-terra": Price(input=1.00, cached_input=0.05, cache_write_30m=1.25, cache_write_12h=2.50, output=5.00),
    "gpt-6-luna": Price(input=0.10, cached_input=0.01, cache_write_30m=0.125, cache_write_12h=0.25, output=0.50),
    "text-embedding-3-large": Price(input=0.13, cached_input=0, output=0),
    "text-embedding-3-small": Price(input=0.02, cached_input=0, output=0),
}
_PRICE_OVERRIDES = TypeAdapter(dict[str, Price])


def price_table(overrides_json: str = "") -> dict[str, Price]:
    """The defaults, with each OPENAI_PRICING_JSON entry replacing that model's prices."""
    return DEFAULT_PRICES | _PRICE_OVERRIDES.validate_json(overrides_json or "{}")


def estimate_cost(tokens: Mapping[str, int], price: Price) -> float:
    """§3.6. Cached reads and cache writes are disjoint parts of input_tokens; cache writes without
    a TTL split are priced at the 30-minute rate; reasoning_tokens are already inside
    output_tokens and are never billed again."""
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


def record_usage(record: dict[str, Any], insert: Callable[[dict[str, Any]], object], fallback_path: Path) -> None:
    """Persist one ledger row without ever raising, so the caller still gets the paid result (or
    the original error). A row MongoDB refuses is appended to the JSONL fallback file; replay it
    with `mongoimport --db TAMARA --collection api_usage --file <fallback_path>`."""
    try:
        insert(record)
        return
    except Exception as exc:
        logger.error("api_usage insert failed (%s); appending the row to %s", type(exc).__name__, fallback_path)
    line = json_util.dumps(record)  # Extended JSON, as mongoimport expects
    try:
        fallback_path.parent.mkdir(parents=True, exist_ok=True)
        with _fallback_lock, fallback_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")
    except OSError:
        logger.exception("api_usage fallback write failed; the row survives only in this log: %s", line)


def rollup(groups: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Totals and by_* breakdowns (§4.2) from the ledger's $group rows."""
    totals: Counter[str] = Counter()
    breakdowns: dict[str, defaultdict[Any, Counter[str]]] = {name: defaultdict(Counter) for name in BREAKDOWNS}
    for group in groups:
        keys = group["_id"]
        metrics = Counter({name: value for name, value in group.items() if name != "_id"})
        metrics["errors"] = metrics["calls"] if keys.get("status") == "error" else 0
        totals.update(metrics)
        for name, rows in breakdowns.items():
            rows[keys.get(name)].update(metrics)
    summary: dict[str, Any] = {"totals": _rounded(totals)}
    for name, rows in breakdowns.items():
        ordered = sorted(rows.items(), key=lambda item: (item[0] is None, str(item[0])))  # null keys last
        summary[f"by_{name}"] = [{"key": key, **_rounded(metrics)} for key, metrics in ordered]
    return summary


def usage_block(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The `usage` block of one ingest: its ledger rows summed, in total and per operation."""
    groups = [
        {
            "_id": {"operation": row["operation"], "status": row["status"]},
            "calls": 1,
            **{name: row[name] for name in (*USAGE_TOKEN_FIELDS, "estimated_cost_usd")},
        }
        for row in records
    ]
    summary = rollup(groups)
    return {**summary["totals"], "by_operation": {row.pop("key"): row for row in summary["by_operation"]}}


def _rounded(metrics: Counter[str]) -> dict[str, Any]:
    return {**metrics, "estimated_cost_usd": round(metrics["estimated_cost_usd"], 8)}
