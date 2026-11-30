"""The ops database (MONGODB_DB): the ping behind /health and the api_usage ledger (PLAN.md §3.6).

Partner collections (documents, document_vector_embeddings, figure_summaries) live in
app/storage/partner_store.py.
"""

from datetime import UTC, datetime
from typing import Any

from pymongo.database import Database

from app.rag.usage import USAGE_TOKEN_FIELDS

Doc = dict[str, Any]

# (keys, options); create_index is a no-op when the same index already exists.
INDEXES: list[tuple[list[tuple[str, int]], Doc]] = [
    ([("day", 1)], {"name": "day"}),
    ([("project_id", 1), ("day", 1)], {"name": "project_day"}),
]
# §4.2: the single $group key; Python rolls the groups up into totals and by_* breakdowns.
USAGE_KEYS = ("day", "operation", "model", "environment", "client_tag", "status")


def utcnow() -> datetime:
    return datetime.now(UTC)


class MongoStore:
    """AIClient's ledger sink and the usage summary's only data source."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.usage = db["api_usage"]

    def ping(self) -> None:
        self.db.command("ping")

    def ensure_indexes(self) -> None:
        for keys, options in INDEXES:
            self.usage.create_index(keys, **options)

    def insert_usage(self, record: Doc) -> None:
        self.usage.insert_one(record)

    def usage_summary_groups(self, start: str, end: str, filters: Doc) -> list[Doc]:
        """Ledger groups for the inclusive YYYY-MM-DD range and the non-null filters: one $match and
        one $group on USAGE_KEYS (`day` is stored: mongomock has no $dateTrunc)."""
        match = {"day": {"$gte": start, "$lte": end}}
        match |= {name: value for name, value in filters.items() if value is not None}
        sums = {name: {"$sum": f"${name}"} for name in (*USAGE_TOKEN_FIELDS, "estimated_cost_usd")}
        group = {"_id": {key: f"${key}" for key in USAGE_KEYS}, "calls": {"$sum": 1}, **sums}
        return list(self.usage.aggregate([{"$match": match}, {"$group": group}]))
