"""PartnerTenantStore and open_mongo: DOCUMENTATION_<tenantId> routing, the job's start, failure
marks that land only while processing, the summary, the commit guard and its transaction
fallback, api_usage inserts and short-lived connections. mongomock throughout."""

from datetime import UTC, datetime

import certifi
import pytest
from bson import ObjectId
from pymongo.errors import BulkWriteError, OperationFailure

from app.errors import AppError, RateLimitExceededError, UpstreamUnavailableError
from app.storage import partner_store
from app.storage.partner_store import PartnerTenantStore, is_permanent_skip, open_mongo, tenant_db_name
from factories import make_settings

DOC_ID = "6650f0c2e4b0a1b2c3d4e5f6"
OTHER_ID = "6650f0c2e4b0a1b2c3d4e5f7"
WRITTEN = ("embeddingStatus", "documentParsedStatus", "embeddingSkipReason", "summary")
STAMP = datetime(2026, 11, 1, 9, 30, tzinfo=UTC)
PARTNER_DOC = {
    "_id": ObjectId(DOC_ID),
    "building": "HQ",
    "category": "manuals",
    "isDeleted": False,
    "tags": ["safety"],
    "notes": "keep",
    "createdAt": STAMP,
    "updatedAt": STAMP,
}


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path / "uploads")


@pytest.fixture
def store(mongo, settings):
    return PartnerTenantStore(mongo, "acme", settings)


def row(number, document_id=DOC_ID):
    return {"_id": ObjectId(), "documentId": document_id, "chunkNumber": number, "chunkData": f"fresh {number}"}


def status(store):
    doc = store.documents.find_one({"_id": ObjectId(DOC_ID)})
    return {name: doc[name] for name in WRITTEN if name in doc}


def untouched(store):
    """Every field this service never writes is exactly as the partner stored it."""
    doc = store.documents.find_one({"_id": ObjectId(DOC_ID)})
    return {name: value for name, value in doc.items() if name not in WRITTEN} == PARTNER_DOC


class FakeSession:
    """A session whose transaction runs the callback, or fails like the given server would."""

    def __init__(self, error=None):
        self.error = error
        self.transactions = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def with_transaction(self, callback):
        self.transactions += 1
        if self.error:
            raise self.error
        return callback(None)  # mongomock collections refuse a real session object


class SessionClient:
    """mongomock plus start_session, like a replica set (or a standalone server)."""

    def __init__(self, inner, session):
        self.inner = inner
        self.session = session

    def __getitem__(self, name):
        return self.inner[name]

    def start_session(self):
        return self.session


# --- routing ---


def test_every_write_lands_in_documentation_tenant_and_nowhere_else(mongo, store):
    assert {c.database.name for c in (store.documents, store.embeddings, store.usage)} == {"DOCUMENTATION_acme"}
    store.documents.insert_one(dict(PARTNER_DOC))
    store.start(DOC_ID)
    store.commit_embeddings(DOC_ID, [row(0)])
    store.save_summary(DOC_ID, "A summary.")
    store.insert_usage([{"_id": ObjectId(), "operation": "embedding"}])
    assert mongo.list_database_names() == ["DOCUMENTATION_acme"]
    assert set(mongo["DOCUMENTATION_acme"].list_collection_names()) == {"documents", "document_vector_embeddings", "api_usage"}


def test_the_prefix_comes_from_settings(mongo, tmp_path):
    custom = make_settings(tmp_path, tenant_db_prefix="DOCS_")
    assert PartnerTenantStore(mongo, "acme", custom).documents.database.name == "DOCS_acme"


@pytest.mark.parametrize("tenant_id", ["", "a" * 50, "two words", "x/y", "tenant\n", "dot.ted", None])
def test_tenant_ids_must_make_a_valid_database_name(mongo, settings, tenant_id):
    with pytest.raises(AppError) as caught:
        PartnerTenantStore(mongo, tenant_id, settings)
    assert (caught.value.status_code, caught.value.code) == (400, "invalid_tenant_id")
    assert "1-49 letters" in caught.value.detail
    assert is_permanent_skip(caught.value)


def test_the_longest_tenant_id_fills_63_characters(settings):
    assert len(tenant_db_name(settings, "a" * 49)) == 63


def test_without_a_prefix_a_tenant_may_not_name_a_system_database(mongo, tmp_path):
    bare = make_settings(tmp_path, tenant_db_prefix="")
    with pytest.raises(AppError, match="tenantId"):
        PartnerTenantStore(mongo, "Admin", bare)
    assert tenant_db_name(bare, "acme") == "acme"


# --- start ---


@pytest.mark.parametrize(
    ("before", "previous"),
    [
        ({}, {}),
        ({"embeddingStatus": "pending"}, {"embeddingStatus": "pending"}),
        (
            {"embeddingStatus": "skipped", "embeddingSkipReason": "corrupt_file"},
            {"embeddingStatus": "skipped", "embeddingSkipReason": "corrupt_file"},
        ),
    ],
    ids=["new", "pending", "skipped-before"],
)
def test_start_marks_a_live_document_processing_and_returns_what_it_replaced(store, before, previous):
    store.documents.insert_one({**PARTNER_DOC, **before})
    assert store.start(DOC_ID) == previous
    assert status(store) == {"embeddingStatus": "processing"}
    assert untouched(store)


@pytest.mark.parametrize("existing", [{"isDeleted": True}, None], ids=["deleted", "missing"])
def test_start_refuses_a_deleted_or_missing_document_and_writes_nothing(store, existing):
    if existing:
        store.documents.insert_one({"_id": ObjectId(DOC_ID), **existing})
    with pytest.raises(AppError) as caught:
        store.start(DOC_ID)
    assert (caught.value.status_code, caught.value.code) == (404, "document_not_found")
    assert store.documents.count_documents({"embeddingStatus": {"$exists": True}}) == 0


def test_start_refuses_an_invalid_document_id(store):
    with pytest.raises(AppError) as caught:
        store.start("not-an-object-id")
    assert (caught.value.status_code, caught.value.code) == (400, "invalid_document_id")


# --- failure marks and the summary ---


def test_failure_marks_touch_only_the_status_fields_of_a_processing_document(store):
    store.documents.insert_one({**PARTNER_DOC, "embeddingStatus": "processing"})
    store.mark_skipped(DOC_ID, "blank_image")
    assert status(store) == {"embeddingStatus": "skipped", "documentParsedStatus": False, "embeddingSkipReason": "blank_image"}
    assert untouched(store)

    store.documents.update_one({}, {"$set": {"embeddingStatus": "processing"}})
    store.mark_failed(DOC_ID)
    assert status(store) == {"embeddingStatus": "failed", "documentParsedStatus": False}
    assert untouched(store)


@pytest.mark.parametrize("current", [{"embeddingStatus": "done"}, {"embeddingStatus": "processing", "isDeleted": True}], ids=["finished-meanwhile", "deleted"])
def test_failure_marks_never_override_a_finished_or_deleted_document(store, current):
    store.documents.insert_one({**PARTNER_DOC, **current})
    store.mark_failed(DOC_ID)
    store.mark_skipped(DOC_ID, "corrupt_file")
    store.restore_status(DOC_ID, {"embeddingStatus": "pending"})
    assert status(store) == {"embeddingStatus": current["embeddingStatus"]}


@pytest.mark.parametrize(
    "previous",
    [{}, {"embeddingStatus": "pending"}, {"embeddingStatus": "skipped", "embeddingSkipReason": "corrupt_file"}],
    ids=["none", "pending", "skipped"],
)
def test_restore_status_puts_back_exactly_what_start_replaced(store, previous):
    store.documents.insert_one({**PARTNER_DOC, **previous})
    replaced = store.start(DOC_ID)
    store.restore_status(DOC_ID, replaced)
    assert status(store) == previous
    assert untouched(store)


def test_save_summary_writes_only_summary_and_never_on_a_deleted_document(store):
    store.documents.insert_many([{**PARTNER_DOC, "embeddingStatus": "done"}, {"_id": ObjectId(OTHER_ID), "isDeleted": True}])
    store.save_summary(DOC_ID, "A concise summary.")
    store.save_summary(OTHER_ID, "ignored")
    assert status(store) == {"embeddingStatus": "done", "summary": "A concise summary."}
    assert untouched(store)
    assert "summary" not in store.documents.find_one({"_id": ObjectId(OTHER_ID)})


# --- commit ---


def test_commit_replaces_only_this_documents_rows(store):
    store.documents.insert_one({**PARTNER_DOC, "embeddingStatus": "processing", "embeddingSkipReason": "stale"})
    store.embeddings.insert_many([row(0) | {"chunkData": "old"}, row(0, OTHER_ID) | {"chunkData": "other"}])

    store.commit_embeddings(DOC_ID, [row(0), row(1)])

    stored = sorted((r["documentId"], r["chunkNumber"], r["chunkData"]) for r in store.embeddings.find())
    assert stored == [(DOC_ID, 0, "fresh 0"), (DOC_ID, 1, "fresh 1"), (OTHER_ID, 0, "other")]
    assert status(store) == {"embeddingStatus": "done", "documentParsedStatus": True}
    assert untouched(store)

    store.commit_embeddings(DOC_ID, [])  # no rows at all: the old ones still go
    assert [r["documentId"] for r in store.embeddings.find()] == [OTHER_ID]


@pytest.mark.parametrize("existing", [{"isDeleted": True}, None], ids=["deleted", "missing"])
def test_commit_aborts_for_a_deleted_or_missing_document(store, existing):
    if existing:
        store.documents.insert_one({"_id": ObjectId(DOC_ID), **existing})
    store.embeddings.insert_one(row(0) | {"chunkData": "kept"})
    with pytest.raises(AppError) as caught:
        store.commit_embeddings(DOC_ID, [row(1)])
    assert (caught.value.status_code, caught.value.code) == (404, "document_not_found")
    assert is_permanent_skip(caught.value)
    assert [r["chunkData"] for r in store.embeddings.find()] == ["kept"]
    assert store.documents.count_documents({"embeddingStatus": {"$exists": True}}) == 0


# --- transactions ---


def test_commit_runs_inside_a_transaction_when_the_deployment_has_them(mongo, settings):
    session = FakeSession()
    store = PartnerTenantStore(SessionClient(mongo, session), "acme", settings)
    store.documents.insert_one(dict(PARTNER_DOC))
    store.commit_embeddings(DOC_ID, [row(0)])
    assert session.transactions == 1
    assert store.embeddings.count_documents({"documentId": DOC_ID}) == 1
    assert status(store)["embeddingStatus"] == "done"


def test_a_standalone_server_falls_back_to_ordered_writes(mongo, settings):
    refusal = OperationFailure("Transaction numbers are only allowed on a replica set member or mongos", code=20)
    session = FakeSession(refusal)
    store = PartnerTenantStore(SessionClient(mongo, session), "acme", settings)
    store.documents.insert_one(dict(PARTNER_DOC))
    store.commit_embeddings(DOC_ID, [row(0)])
    assert session.transactions == 1
    assert store.embeddings.count_documents({"documentId": DOC_ID}) == 1


def test_any_other_transaction_error_propagates(mongo, settings):
    store = PartnerTenantStore(SessionClient(mongo, FakeSession(OperationFailure("WriteConflict", code=112))), "acme", settings)
    store.documents.insert_one(dict(PARTNER_DOC))
    with pytest.raises(OperationFailure):
        store.commit_embeddings(DOC_ID, [row(0)])
    assert store.embeddings.count_documents({}) == 0


# --- api_usage ---


def test_usage_rows_are_inserted_unordered_so_a_replayed_row_never_blocks_the_rest(store):
    landed = {"_id": ObjectId(), "operation": "embedding"}
    store.insert_usage([landed])
    fresh = {"_id": ObjectId(), "operation": "summary"}
    with pytest.raises(BulkWriteError):
        store.insert_usage([dict(landed), fresh])
    assert sorted(r["operation"] for r in store.usage.find()) == ["embedding", "summary"]


# --- skipped vs failed ---


@pytest.mark.parametrize(
    ("exc", "permanent"),
    [
        (AppError(404, "document_not_found", "Gone."), True),
        (AppError(400, "url_not_allowed", "Refused."), True),
        (AppError(400, "blank_image", "Blank."), True),
        (UpstreamUnavailableError(), False),
        (RateLimitExceededError(), False),
        (AppError(500, "fetch_failed", "Retry."), False),
        (AppError(500, "malware_scan_failed", "Retry."), False),
        (RuntimeError("boom"), False),
    ],
)
def test_permanent_rejections_are_skipped_and_the_rest_retried(exc, permanent):
    assert is_permanent_skip(exc) is permanent


# --- open_mongo ---


class RecordingClient:
    made: list["RecordingClient"] = []

    def __init__(self, uri, **options):
        self.uri, self.options, self.closed = uri, options, False
        RecordingClient.made.append(self)

    def close(self):
        self.closed = True


@pytest.fixture
def recording(monkeypatch):
    RecordingClient.made = []
    monkeypatch.setattr(partner_store, "MongoClient", RecordingClient)
    return RecordingClient.made


def test_open_mongo_makes_a_small_tls_client_and_always_closes_it(settings, recording):
    with open_mongo(settings) as client:
        assert not client.closed
    with pytest.raises(RuntimeError), open_mongo(settings):
        raise RuntimeError("the phase failed")
    first, second = recording
    assert first.closed and second.closed
    assert first.uri == settings.mongodb_uri
    assert first.options == {
        "tlsCAFile": certifi.where(),
        "serverSelectionTimeoutMS": 5000,
        "tz_aware": True,
        "maxPoolSize": 2,
        "appname": "multimodal-rag-worker",
    }
