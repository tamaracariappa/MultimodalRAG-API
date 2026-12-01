"""The partner's MongoDB collections for one tenant: database TENANT_DB_PREFIX + tenantId
(DOCUMENTATION_<tenantId>) on the shared cluster. Exactly three collections are written:

- document_vector_embeddings: a document's rows are replaced (delete by documentId, insert).
- documents: only embeddingStatus, documentParsedStatus, embeddingSkipReason and summary, and
  only on a row that is not isDeleted. A documents row is never inserted or deleted.
- api_usage: the job's ledger rows, inserted.

open_mongo connects for one job phase and closes right after, so no connection is held while a
file downloads, parses or waits on OpenAI.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import certifi
from bson import ObjectId
from bson.errors import InvalidId
from pymongo import MongoClient
from pymongo.errors import OperationFailure

from app.config import Settings
from app.errors import AppError

Doc = dict[str, Any]

TENANT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,63}$"
OBJECT_ID_PATTERN = r"^[0-9a-fA-F]{24}$"
TENANT_ID_RE = re.compile(TENANT_ID_PATTERN)
MAX_DB_NAME_CHARS = 63  # MongoDB database names are shorter than 64 characters
SYSTEM_DBS = {"admin", "config", "local"}
ILLEGAL_OPERATION = 20  # what a standalone server answers to a transaction
LIVE = {"isDeleted": {"$ne": True}}
STATUS_FIELDS = ("embeddingStatus", "embeddingSkipReason")  # what start() replaces


@contextmanager
def open_mongo(settings: Settings) -> Iterator[MongoClient]:
    """A short-lived client for one job phase, closed on the way out whatever happens."""
    client = MongoClient(
        settings.mongodb_uri,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=5000,
        tz_aware=True,
        maxPoolSize=2,
        appname="multimodal-rag-worker",
    )
    try:
        yield client
    finally:
        client.close()


def tenant_db_name(settings: Settings, tenant_id: str) -> str:
    """TENANT_DB_PREFIX + tenantId. A tenantId that would not make a valid, non-system database
    name of at most MAX_DB_NAME_CHARS characters is refused (400: the job is never retried)."""
    name = f"{settings.tenant_db_prefix}{tenant_id}"
    if (
        not isinstance(tenant_id, str)
        or not TENANT_ID_RE.fullmatch(tenant_id)
        or len(name) > MAX_DB_NAME_CHARS
        or name.lower() in SYSTEM_DBS
    ):
        longest = MAX_DB_NAME_CHARS - len(settings.tenant_db_prefix)
        raise AppError(400, "invalid_tenant_id", f"tenantId must be 1-{longest} letters, digits, '_' or '-'.")
    return name


def is_permanent_skip(exc: BaseException) -> bool:
    """True when a retry cannot help (4xx: the document is missing or deleted, or its file, URL or
    image is refused): mark the document skipped and do not retry the BullMQ job. Anything else is
    transient."""
    return isinstance(exc, AppError) and 400 <= exc.status_code < 500


class PartnerTenantStore:
    """One tenant's collections on an open client (see open_mongo)."""

    def __init__(self, client: Any, tenant_id: str, settings: Settings) -> None:
        db = client[tenant_db_name(settings, tenant_id)]
        self.client = client
        self.documents = db["documents"]
        self.embeddings = db["document_vector_embeddings"]
        self.usage = db["api_usage"]

    # --- documents ---

    def start(self, document_id: str) -> Doc:
        """Mark a live document processing in one atomic update and return what it replaced (its
        embeddingStatus and embeddingSkipReason, for restore_status). 404 when the document is
        missing or deleted: nothing is written."""
        before = self.documents.find_one_and_update(
            {"_id": _object_id(document_id), **LIVE},
            {"$set": {"embeddingStatus": "processing"}, "$unset": {"embeddingSkipReason": ""}},
            projection=dict.fromkeys(STATUS_FIELDS, True),  # _id included: a match is never empty
        )
        if before is None:
            raise _gone(document_id)
        return {name: before[name] for name in STATUS_FIELDS if name in before}

    def save_summary(self, document_id: str, summary: str) -> None:
        self.documents.update_one({"_id": _object_id(document_id), **LIVE}, {"$set": {"summary": summary}})

    def mark_skipped(self, document_id: str, reason: str) -> None:
        """A permanent rejection (is_permanent_skip); `reason` is the error code."""
        fields = {"embeddingStatus": "skipped", "documentParsedStatus": False, "embeddingSkipReason": reason}
        self._finish(document_id, {"$set": fields})

    def mark_failed(self, document_id: str) -> None:
        fields = {"embeddingStatus": "failed", "documentParsedStatus": False}
        self._finish(document_id, {"$set": fields, "$unset": {"embeddingSkipReason": ""}})

    def restore_status(self, document_id: str, previous: Doc) -> None:
        """Put back what start() replaced: a rate-limited job is retried later, never marked failed."""
        unset = {name: "" for name in STATUS_FIELDS if name not in previous}
        self._finish(document_id, {op: fields for op, fields in (("$set", previous), ("$unset", unset)) if fields})

    def _finish(self, document_id: str, update: Doc) -> None:
        """A failure outcome lands only on a live document that is still processing: when another
        run of the job finished it meanwhile, that outcome stands."""
        self.documents.update_one({"_id": _object_id(document_id), **LIVE, "embeddingStatus": "processing"}, update)

    # --- document_vector_embeddings ---

    def commit_embeddings(self, document_id: str, docs: list[Doc]) -> None:
        """Replace the document's rows and mark it done, unless it is missing or deleted. One
        transaction where the deployment has them (Atlas); a standalone server or mongomock runs
        the same steps in order, rows first, so a crash never marks a document done early."""
        oid = _object_id(document_id)
        try:
            with self.client.start_session() as session:
                session.with_transaction(lambda txn: self._commit(oid, str(document_id), docs, txn))
        except NotImplementedError:  # mongomock has no sessions
            self._commit(oid, str(document_id), docs, None)
        except OperationFailure as exc:
            if exc.code != ILLEGAL_OPERATION:
                raise
            self._commit(oid, str(document_id), docs, None)

    def _commit(self, oid: ObjectId, document_id: str, docs: list[Doc], session: Any) -> None:
        live = {"_id": oid, **LIVE}
        if self.documents.find_one(live, {"_id": 1}, session=session) is None:
            raise _gone(document_id)
        self.embeddings.delete_many({"documentId": document_id}, session=session)
        if docs:
            self.embeddings.insert_many(docs, session=session)
        done = {"$set": {"embeddingStatus": "done", "documentParsedStatus": True}, "$unset": {"embeddingSkipReason": ""}}
        self.documents.update_one(live, done, session=session)

    # --- api_usage ---

    def insert_usage(self, records: list[Doc]) -> None:
        """Unordered: a row that already landed (a replay) never blocks the others."""
        self.usage.insert_many(records, ordered=False)


def _object_id(document_id: str) -> ObjectId:
    try:
        return ObjectId(document_id)
    except (InvalidId, TypeError) as exc:
        raise AppError(400, "invalid_document_id", "The document id is not a valid ObjectId.") from exc


def _gone(document_id: str) -> AppError:
    return AppError(404, "document_not_found", f"Document {document_id} is missing or deleted.")
