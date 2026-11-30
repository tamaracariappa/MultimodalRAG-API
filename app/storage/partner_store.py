"""The partner's MongoDB collections for one tenant: `documents`, `document_vector_embeddings`,
`figure_summaries` and `api_usage`.

All four live in db_name (MONGODB_DB, TAMARA) unless use_tenant_db=True, which moves the first
three into a database named after the tenant and keeps api_usage in ops_db_name. On `documents`
only embeddingStatus, documentParsedStatus and embeddingSkipReason are ever written.
"""

import re
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.errors import OperationFailure

from app.errors import AppError
from app.storage.mongo_store import Doc

TENANT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
SYSTEM_DBS = {"admin", "config", "local"}
ILLEGAL_OPERATION = 20  # what a standalone server answers to a transaction


def is_permanent_skip(exc: BaseException) -> bool:
    """True when a retry cannot help (4xx: the document is missing or deleted, or its file is
    refused): mark the document skipped and do not retry the BullMQ job. Anything else is
    transient: mark it failed and let BullMQ retry."""
    return isinstance(exc, AppError) and 400 <= exc.status_code < 500


class PartnerTenantStore:
    def __init__(
        self,
        mongo_client: Any,
        tenant_id: str,
        *,
        db_name: str = "TAMARA",
        ops_db_name: str = "TAMARA",
        use_tenant_db: bool = False,
    ) -> None:
        if not isinstance(tenant_id, str) or not TENANT_ID_RE.fullmatch(tenant_id):
            raise ValueError("tenant_id must be 1-64 letters, digits, '_' or '-'.")
        if use_tenant_db and tenant_id.lower() in SYSTEM_DBS:
            raise ValueError(f"tenant_id {tenant_id!r} names a MongoDB system database.")
        self.client = mongo_client
        self.tenant_id = tenant_id
        data = mongo_client[tenant_id if use_tenant_db else db_name]
        self.documents = data["documents"]
        self.embeddings = data["document_vector_embeddings"]
        self.summaries = data["figure_summaries"]
        self.usage = mongo_client[ops_db_name if use_tenant_db else db_name]["api_usage"]

    # --- documents ---

    def read_document(self, document_id: str) -> Doc:
        doc = self.documents.find_one({"_id": _object_id(document_id), "isDeleted": {"$ne": True}})
        if doc is None:
            raise _gone(document_id)
        return doc

    def mark_processing(self, document_id: str) -> None:
        self._mark(document_id, {"$set": {"embeddingStatus": "processing"}, "$unset": {"embeddingSkipReason": ""}})

    def mark_skipped(self, document_id: str, reason: str) -> None:
        """A permanent rejection (is_permanent_skip); `reason` is the error code."""
        fields = {"embeddingStatus": "skipped", "documentParsedStatus": False, "embeddingSkipReason": reason}
        self._mark(document_id, {"$set": fields})

    def mark_failed(self, document_id: str) -> None:
        fields = {"embeddingStatus": "failed", "documentParsedStatus": False}
        self._mark(document_id, {"$set": fields, "$unset": {"embeddingSkipReason": ""}})

    def _mark(self, document_id: str, update: Doc) -> None:
        self.documents.update_one({"_id": _object_id(document_id)}, update)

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
        live = {"_id": oid, "isDeleted": {"$ne": True}}
        if self.documents.find_one(live, {"_id": 1}, session=session) is None:
            raise _gone(document_id)
        self.embeddings.delete_many({"documentId": document_id}, session=session)
        if docs:
            self.embeddings.insert_many(docs, session=session)
        done = {"$set": {"embeddingStatus": "done", "documentParsedStatus": True}, "$unset": {"embeddingSkipReason": ""}}
        self.documents.update_one(live, done, session=session)

    # --- figure_summaries (the cache summarize_figures and transcribe_pages read and write) ---

    def cached_summaries(self, keys: list[str]) -> dict[str, str]:
        """Keys are stored as `<tenant_id>:<key>`, so a tenant never reads another's descriptions."""
        prefix = f"{self.tenant_id}:"
        found = self.summaries.find({"_id": {"$in": [prefix + key for key in keys]}}, {"summary": 1})
        return {doc["_id"].removeprefix(prefix): doc["summary"] for doc in found}

    def cache_summary(self, key: str, doc: Doc) -> None:
        """First writer wins ($setOnInsert)."""
        self.summaries.update_one(
            {"_id": f"{self.tenant_id}:{key}"}, {"$setOnInsert": {**doc, "tenant_id": self.tenant_id}}, upsert=True
        )

    # --- api_usage (AIClient's ledger sink) ---

    def insert_usage(self, record: Doc) -> None:
        self.usage.insert_one(record)


def _object_id(document_id: str) -> ObjectId:
    try:
        return ObjectId(document_id)
    except (InvalidId, TypeError) as exc:
        raise AppError(400, "invalid_document_id", "The document id is not a valid ObjectId.") from exc


def _gone(document_id: str) -> AppError:
    return AppError(404, "document_not_found", f"Document {document_id} is missing or deleted.")
