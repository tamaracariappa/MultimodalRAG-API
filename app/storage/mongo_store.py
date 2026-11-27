"""MongoDB access (PLAN.md §3): startup indexes, the per-source lock, jobs, the ingest generation
swap, the figure-summary cache, the delete protocol, the read guard and the api_usage ledger.

Every write is a single-document atomic operation; multi-step protocols are ordered so that a
crash leaves either the old or the new state visible (§3.8).
"""

import logging
from datetime import UTC, datetime
from typing import Any

from pymongo import ReturnDocument
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.errors import source_busy, source_not_found, source_project_mismatch

logger = logging.getLogger(__name__)

Doc = dict[str, Any]

# A source in one of these states holds the lock (§3.3 state machine).
BUSY_STATUSES = ["queued", "processing", "deleting"]

# §3.7: (collection, keys, options). create_index is a no-op when the same index already exists.
INDEXES: list[tuple[str, list[tuple[str, int]], Doc]] = [
    ("chunks", [("source_id", 1), ("ingest_id", 1)], {"name": "source_ingest"}),
    ("parents", [("source_id", 1), ("ingest_id", 1)], {"name": "source_ingest"}),
    ("sources", [("status", 1)], {"name": "status"}),
    ("jobs", [("status", 1), ("created_at", 1)], {"name": "status_created"}),
    ("api_usage", [("day", 1)], {"name": "day"}),
    ("api_usage", [("project_id", 1), ("day", 1)], {"name": "project_day"}),
    ("api_usage", [("job_id", 1)], {"name": "job_id", "sparse": True}),
]

# §3.6 ledger counters, summed by every usage aggregation together with estimated_cost_usd.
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
# §4.2: the single $group key; Python rolls the groups up into totals and by_* breakdowns.
USAGE_KEYS = ("day", "operation", "model", "environment", "client_tag", "status")


def utcnow() -> datetime:
    return datetime.now(UTC)


class MongoStore:
    """The only code that touches collections: routes stay thin and tests have one seam."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.chunks = db["chunks"]
        self.parents = db["parents"]
        self.sources = db["sources"]
        self.jobs = db["jobs"]
        self.summaries = db["figure_summaries"]
        self.usage = db["api_usage"]

    def ping(self) -> None:
        self.db.command("ping")

    def ensure_indexes(self, job_ttl_days: int) -> None:
        for collection, keys, options in INDEXES:
            self.db[collection].create_index(keys, **options)
        # Only finished jobs expire: queued and running jobs have no finished_at.
        self.jobs.create_index([("finished_at", 1)], name="finished_ttl", expireAfterSeconds=job_ttl_days * 86400)

    def vector_index_state(self, name: str, dimensions: int) -> str:
        """The Atlas index status (READY, BUILDING, ...), "missing", "mismatch", or "unknown" when
        search indexes cannot be listed. The app never creates, edits or drops this index."""
        try:
            indexes = list(self.chunks.list_search_indexes(name))
        except Exception as exc:  # no permission, or a server/mock without $listSearchIndexes
            logger.warning("Cannot list search indexes (%s); vector_index state is unknown.", type(exc).__name__)
            return "unknown"
        if not indexes:
            return "missing"
        fields = indexes[0].get("latestDefinition", {}).get("fields", [])
        actual = {(f.get("type"), f.get("path"), f.get("numDimensions"), f.get("similarity")) for f in fields}
        required = {
            ("vector", "embedding", dimensions, "cosine"),
            ("filter", "source_id", None, None),
            ("filter", "content_type", None, None),
            ("filter", "project_id", None, None),
        }
        return indexes[0].get("status", "unknown") if required <= actual else "mismatch"

    # --- sources ---

    def get_source(self, source_id: str) -> Doc | None:
        return self.sources.find_one({"_id": source_id})

    def is_unchanged(self, source: Doc, file_hash: str, fingerprint: str) -> bool:
        """§3.8 C. The caller has already rejected another project_id and handles `force`."""
        active = source.get("active_ingest_id")
        if active is None or source.get("file_hash") != file_hash or source.get("config_fingerprint") != fingerprint:
            return False
        live_chunks = self.chunks.count_documents({"source_id": source["_id"], "ingest_id": active})
        return live_chunks == (source.get("counts") or {}).get("chunks")

    def lock_source(self, source_id: str, project_id: str, job_id: str) -> Doc | None:
        """§3.8 A4: lock the source for job_id. Returns the pre-image to restore on rollback,
        or None when the source was created. The unique _id arbitrates races, so no
        upsert-on-duplicate behaviour is assumed (it may differ between mongomock and Atlas)."""
        now = utcnow()
        pre_image = self.sources.find_one_and_update(
            {"_id": source_id, "project_id": project_id, "status": {"$nin": BUSY_STATUSES}},
            {"$set": {"status": "queued", "current_job_id": job_id, "updated_at": now}},
        )
        if pre_image is not None:
            return pre_image
        try:
            self.sources.insert_one(
                {
                    "_id": source_id,
                    "project_id": project_id,
                    "status": "queued",
                    "current_job_id": job_id,
                    "active_ingest_id": None,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        except DuplicateKeyError:
            existing = self.sources.find_one({"_id": source_id}, {"project_id": 1})
            if existing is not None and existing["project_id"] != project_id:
                raise source_project_mismatch(source_id) from None
            raise source_busy(source_id) from None
        return None

    def unlock_source(self, source_id: str, job_id: str, pre_image: Doc | None) -> None:
        """§3.8 A8: undo lock_source after a failed intake, only while job_id still holds the lock."""
        held = {"_id": source_id, "status": "queued", "current_job_id": job_id}
        if pre_image is None:
            self.sources.delete_one(held)
        else:
            self.sources.replace_one(held, pre_image)

    # --- jobs ---

    def insert_job(
        self,
        job_id: str,
        *,
        kind: str,
        source_id: str,
        project_id: str,
        file: Doc,
        options: Doc,
        client_tag: str | None,
        request_id: str,
    ) -> None:
        """A queued job (§3.5). request_id is the intake request's, stamped on the job's ledger rows."""
        self.jobs.insert_one(
            {
                "_id": job_id,
                "kind": kind,
                "source_id": source_id,
                "project_id": project_id,
                "status": "queued",
                "stage": None,
                "file": file,
                "options": options,
                "client_tag": client_tag,
                "request_id": request_id,
                "counts": None,
                "error": None,
                "created_at": utcnow(),
                "started_at": None,
                "finished_at": None,
            }
        )

    def get_job(self, job_id: str) -> Doc | None:
        return self.jobs.find_one({"_id": job_id})

    def find_jobs(self, status: str) -> list[Doc]:
        return list(self.jobs.find({"status": status}).sort("created_at", 1))

    def find_sources(self, status: str) -> list[Doc]:
        return list(self.sources.find({"status": status}))

    def claim_job(self, job_id: str) -> Doc | None:
        """B1: queued -> running. None when the job was cancelled or claimed already."""
        return self.jobs.find_one_and_update(
            {"_id": job_id, "status": "queued"},
            {"$set": {"status": "running", "started_at": utcnow()}},
            return_document=ReturnDocument.AFTER,
        )

    def set_stage(self, job_id: str, stage: str) -> None:
        self.jobs.update_one({"_id": job_id}, {"$set": {"stage": stage}})

    def finish_job(self, job_id: str, status: str, *, counts: Doc | None = None, error: Doc | None = None) -> None:
        self.jobs.update_one(
            {"_id": job_id}, {"$set": {"status": status, "counts": counts, "error": error, "finished_at": utcnow()}}
        )

    # --- ingest generation swap (§3.8 B) ---

    def start_processing(self, source_id: str, job_id: str) -> bool:
        """B2: queued -> processing, only while job_id still holds the source's lock."""
        result = self.sources.update_one(
            {"_id": source_id, "status": "queued", "current_job_id": job_id},
            {"$set": {"status": "processing", "updated_at": utcnow()}},
        )
        return result.matched_count == 1

    def insert_parents(self, parents: list[Doc]) -> None:
        if parents:
            self.parents.insert_many(parents)

    def insert_chunks(self, chunks: list[Doc]) -> None:
        self.chunks.insert_many(chunks)

    def publish(self, source_id: str, job_id: str, live: Doc) -> bool:
        """B5, the only visibility switch: one single-document update makes job_id the live version.
        The source stays locked (processing) until release_source, after the cleanup."""
        now = utcnow()
        result = self.sources.update_one(
            {"_id": source_id, "status": "processing", "current_job_id": job_id},
            {"$set": {**live, "active_ingest_id": job_id, "last_error": None, "ingested_at": now, "updated_at": now}},
        )
        return result.matched_count == 1

    def delete_stale(self, source_id: str, job_id: str) -> None:
        """B6: every version of the source other than job_id's (the previous one and any orphans)."""
        stale = {"source_id": source_id, "ingest_id": {"$ne": job_id}}
        self.chunks.delete_many(stale)
        self.parents.delete_many(stale)

    def release_source(self, source_id: str, job_id: str) -> None:
        self.sources.update_one(
            {"_id": source_id, "status": "processing", "current_job_id": job_id},
            {"$set": {"status": "ready", "updated_at": utcnow()}},
        )

    def delete_version(self, source_id: str, job_id: str) -> None:
        """Rollback: only the rows written under ingest_id = job_id."""
        version = {"source_id": source_id, "ingest_id": job_id}
        self.chunks.delete_many(version)
        self.parents.delete_many(version)

    def fail_source(self, source_id: str, job_id: str, error: Doc) -> None:
        """Release a failed job's lock. The live-version fields stay, so the previous version stays
        queryable; a source DELETE has since taken (deleting) is left alone."""
        self.sources.update_one(
            {"_id": source_id, "current_job_id": job_id, "status": {"$in": ["queued", "processing"]}},
            {"$set": {"status": "failed", "last_error": error, "updated_at": utcnow()}},
        )

    # --- figure_summaries (§3.4) ---

    def cached_summaries(self, keys: list[str]) -> dict[str, str]:
        """One $in lookup: summary_key -> summary."""
        return {doc["_id"]: doc["summary"] for doc in self.summaries.find({"_id": {"$in": keys}}, {"summary": 1})}

    def cache_summary(self, key: str, doc: Doc) -> None:
        """First writer wins ($setOnInsert): a stored summary is never overwritten."""
        self.summaries.update_one({"_id": key}, {"$setOnInsert": doc}, upsert=True)

    # --- read guard (§3.8 G) ---

    def active_figure(self, parent_id: str) -> Doc | None:
        """A figure parent of its source's live version, else None (superseded, rolled back,
        deleting or deleted rows are never served)."""
        parent = self.parents.find_one({"_id": parent_id, "content_type": "figure"})
        if parent is None:
            return None
        source = self.sources.find_one({"_id": parent["source_id"]}, {"active_ingest_id": 1})
        return parent if source is not None and source.get("active_ingest_id") == parent["ingest_id"] else None

    # --- delete (§3.8 D) ---

    def begin_delete(self, source_id: str) -> bool:
        """D1-D2: hide the source from every query, then cancel its job if it was only queued.
        Returns whether a job was cancelled (a worker that claimed it first stops at B2)."""
        pre_image = self.sources.find_one_and_update(
            {"_id": source_id, "status": {"$nin": ["processing", "deleting"]}},
            {"$set": {"status": "deleting", "active_ingest_id": None, "updated_at": utcnow()}},
        )
        if pre_image is None:
            if self.get_source(source_id) is not None:
                raise source_busy(source_id)
            raise source_not_found(source_id)
        if pre_image["status"] != "queued":
            return False
        cancelled = self.jobs.update_one(
            {"_id": pre_image["current_job_id"], "status": "queued"},
            {"$set": {"status": "cancelled", "finished_at": utcnow()}},
        )
        return cancelled.modified_count == 1

    def purge_source_rows(self, source_id: str) -> tuple[int, int]:
        """D3 (rows): every chunk and parent of the source, all versions. Returns (chunks, parents)."""
        chunks = self.chunks.delete_many({"source_id": source_id}).deleted_count
        parents = self.parents.delete_many({"source_id": source_id}).deleted_count
        return chunks, parents

    def finish_delete(self, source_id: str) -> None:
        """D4: jobs (TTL), api_usage (audit) and figure_summaries (shared cache) are kept on purpose."""
        self.sources.delete_one({"_id": source_id, "status": "deleting"})

    # --- api_usage (§3.6) ---

    def insert_usage(self, record: Doc) -> None:
        self.usage.insert_one(record)

    def usage_summary_groups(self, start: str, end: str, filters: Doc) -> list[Doc]:
        """§4.2: ledger groups for the inclusive YYYY-MM-DD range and the non-null filters."""
        match = {"day": {"$gte": start, "$lte": end}}
        match |= {name: value for name, value in filters.items() if value is not None}
        return self._usage_groups(match)

    def job_usage(self, job_id: str) -> list[Doc]:
        """Ledger groups of one ingest or backfill job, for the `usage` block of GET /jobs/{id}."""
        return self._usage_groups({"job_id": job_id})

    def _usage_groups(self, match: Doc) -> list[Doc]:
        """One $match and one $group on USAGE_KEYS (`day` is stored: mongomock has no $dateTrunc)."""
        sums = {name: {"$sum": f"${name}"} for name in (*USAGE_TOKEN_FIELDS, "estimated_cost_usd")}
        group = {"_id": {key: f"${key}" for key in USAGE_KEYS}, "calls": {"$sum": 1}, **sums}
        return list(self.usage.aggregate([{"$match": match}, {"$group": group}]))
