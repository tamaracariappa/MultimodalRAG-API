"""PartnerTenantStore: database routing (TAMARA unless opted in), the three-field contract on
`documents`, the HTTP claim (404/409), deletes, the commit guard and its transaction fallback,
skipped vs failed, and the tenant-namespaced figure cache. mongomock throughout."""

from datetime import UTC, datetime

import pytest
from bson import ObjectId
from pymongo.errors import OperationFailure

from app.errors import AppError, UpstreamUnavailableError
from app.storage.partner_store import PartnerTenantStore, is_permanent_skip

DOC_ID = "6650f0c2e4b0a1b2c3d4e5f6"
OTHER_ID = "6650f0c2e4b0a1b2c3d4e5f7"
EMBEDDING_FIELDS = ("embeddingStatus", "documentParsedStatus", "embeddingSkipReason")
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


def row(number, document_id=DOC_ID):
    return {"_id": ObjectId(), "documentId": document_id, "chunkNumber": number, "chunkData": f"fresh {number}"}


def status(store):
    doc = store.documents.find_one({"_id": ObjectId(DOC_ID)})
    return {name: doc[name] for name in EMBEDDING_FIELDS if name in doc}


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


def test_by_default_every_collection_stays_in_tamara(mongo):
    store = PartnerTenantStore(mongo, "TOAST")
    assert {c.database.name for c in (store.documents, store.embeddings, store.summaries)} == {"TAMARA"}
    store.documents.insert_one(dict(PARTNER_DOC))
    store.commit_embeddings(DOC_ID, [row(0)])
    store.cache_summary("key", {"summary": "A diagram."})
    assert mongo.list_database_names() == ["TAMARA"]  # never a TOAST database


def test_tenant_databases_are_opt_in(mongo):
    store = PartnerTenantStore(mongo, "TOAST", db_name="TAMARA", use_tenant_db=True)
    assert [c.database.name for c in (store.documents, store.embeddings, store.summaries)] == ["TOAST"] * 3


@pytest.mark.parametrize("tenant_id", ["", "a" * 64, "two words", "x/y", "tenant\n", None])
def test_tenant_ids_are_validated(mongo, tenant_id):
    with pytest.raises(ValueError, match="tenant_id"):
        PartnerTenantStore(mongo, tenant_id)


def test_a_tenant_database_may_not_be_a_system_database(mongo):
    with pytest.raises(ValueError, match="system database"):
        PartnerTenantStore(mongo, "Admin", use_tenant_db=True)
    assert PartnerTenantStore(mongo, "admin").documents.database.name == "TAMARA"  # only a key prefix here


# --- documents ---


def test_read_document_takes_a_string_id_and_never_returns_a_deleted_document(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.documents.insert_many([dict(PARTNER_DOC), {"_id": ObjectId(OTHER_ID), "isDeleted": True}])
    assert store.read_document(DOC_ID)["building"] == "HQ"
    for missing in (OTHER_ID, "6650f0c2e4b0a1b2c3d4e5f8"):
        with pytest.raises(AppError) as caught:
            store.read_document(missing)
        assert (caught.value.status_code, caught.value.code) == (404, "document_not_found")
    with pytest.raises(AppError) as caught:
        store.read_document("not-an-object-id")
    assert (caught.value.status_code, caught.value.code) == (400, "invalid_document_id")


def test_status_updates_touch_only_the_three_embedding_fields(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.documents.insert_one(dict(PARTNER_DOC))

    store.mark_skipped(DOC_ID, "unsupported_file_type")
    assert status(store) == {
        "embeddingStatus": "skipped",
        "documentParsedStatus": False,
        "embeddingSkipReason": "unsupported_file_type",
    }
    store.mark_processing(DOC_ID)
    assert status(store) == {"embeddingStatus": "processing", "documentParsedStatus": False}
    store.mark_failed(DOC_ID)
    assert status(store) == {"embeddingStatus": "failed", "documentParsedStatus": False}
    store.commit_embeddings(DOC_ID, [])
    assert status(store) == {"embeddingStatus": "done", "documentParsedStatus": True}

    doc = store.documents.find_one()
    assert {name: value for name, value in doc.items() if name not in EMBEDDING_FIELDS} == PARTNER_DOC


def test_commit_replaces_only_this_documents_rows(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.documents.insert_one({**PARTNER_DOC, "embeddingSkipReason": "stale"})
    store.embeddings.insert_many([row(0) | {"chunkData": "old"}, row(0, OTHER_ID) | {"chunkData": "other"}])

    store.commit_embeddings(DOC_ID, [row(0), row(1)])

    stored = sorted((r["documentId"], r["chunkNumber"], r["chunkData"]) for r in store.embeddings.find())
    assert stored == [(DOC_ID, 0, "fresh 0"), (DOC_ID, 1, "fresh 1"), (OTHER_ID, 0, "other")]
    assert status(store) == {"embeddingStatus": "done", "documentParsedStatus": True}


@pytest.mark.parametrize("existing", [{"isDeleted": True}, None], ids=["deleted", "missing"])
def test_commit_aborts_for_a_deleted_or_missing_document(mongo, existing):
    store = PartnerTenantStore(mongo, "acme")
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


def test_commit_runs_inside_a_transaction_when_the_deployment_has_them(mongo):
    session = FakeSession()
    store = PartnerTenantStore(SessionClient(mongo, session), "acme")
    store.documents.insert_one(dict(PARTNER_DOC))
    store.commit_embeddings(DOC_ID, [row(0)])
    assert session.transactions == 1
    assert store.embeddings.count_documents({"documentId": DOC_ID}) == 1
    assert status(store)["embeddingStatus"] == "done"


def test_a_standalone_server_falls_back_to_ordered_writes(mongo):
    refusal = OperationFailure("Transaction numbers are only allowed on a replica set member or mongos", code=20)
    session = FakeSession(refusal)
    store = PartnerTenantStore(SessionClient(mongo, session), "acme")
    store.documents.insert_one(dict(PARTNER_DOC))
    store.commit_embeddings(DOC_ID, [row(0)])
    assert session.transactions == 1
    assert store.embeddings.count_documents({"documentId": DOC_ID}) == 1


def test_any_other_transaction_error_propagates(mongo):
    store = PartnerTenantStore(SessionClient(mongo, FakeSession(OperationFailure("WriteConflict", code=112))), "acme")
    store.documents.insert_one(dict(PARTNER_DOC))
    with pytest.raises(OperationFailure):
        store.commit_embeddings(DOC_ID, [row(0)])
    assert store.embeddings.count_documents({}) == 0


# --- skipped vs failed ---


@pytest.mark.parametrize(
    ("exc", "permanent"),
    [
        (AppError(404, "document_not_found", "Gone."), True),
        (AppError(400, "url_not_allowed", "Refused."), True),
        (AppError(400, "malicious_file", "No."), True),
        (AppError(409, "document_processing", "Busy."), True),
        (UpstreamUnavailableError(), False),
        (AppError(500, "fetch_failed", "Retry."), False),
        (AppError(500, "malware_scan_failed", "Retry."), False),
        (RuntimeError("boom"), False),
    ],
)
def test_permanent_rejections_are_skipped_and_the_rest_retried(exc, permanent):
    assert is_permanent_skip(exc) is permanent


# --- the HTTP claim, counts and deletes ---


def test_claim_marks_an_idle_document_processing(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.documents.insert_one({**PARTNER_DOC, "embeddingStatus": "skipped", "embeddingSkipReason": "corrupt_file"})
    store.claim(DOC_ID, force=False)
    assert status(store) == {"embeddingStatus": "processing"}


@pytest.mark.parametrize(
    ("existing", "rows", "force", "status_code", "code"),
    [
        ({"embeddingStatus": "done"}, 1, False, 409, "document_exists"),
        ({"embeddingStatus": "processing"}, 0, True, 409, "document_processing"),
        ({"embeddingStatus": "processing"}, 1, False, 409, "document_exists"),
        (None, 1, False, 404, "document_not_found"),
        ({"isDeleted": True}, 0, True, 404, "document_not_found"),
    ],
    ids=["has-rows", "processing-even-forced", "rows-and-processing", "missing-with-stale-rows", "deleted"],
)
def test_claim_refuses_with_404_or_409(mongo, existing, rows, force, status_code, code):
    store = PartnerTenantStore(mongo, "acme")
    if existing is not None:
        store.documents.insert_one({**PARTNER_DOC, **existing})
    store.embeddings.insert_many([row(n) for n in range(rows)] or [row(0, OTHER_ID)])
    with pytest.raises(AppError) as caught:
        store.claim(DOC_ID, force=force)
    assert (caught.value.status_code, caught.value.code) == (status_code, code)


def test_force_claims_a_document_that_already_has_rows(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.documents.insert_one({**PARTNER_DOC, "embeddingStatus": "done"})
    store.embeddings.insert_one(row(0))
    store.claim(DOC_ID, force=True)
    assert status(store)["embeddingStatus"] == "processing"
    assert store.count_embeddings(DOC_ID) == 1  # the rows stay until the new commit replaces them


def test_delete_removes_only_this_documents_rows_even_without_a_document(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.embeddings.insert_many([row(0), row(1), row(0, OTHER_ID)])
    assert store.delete_embeddings(DOC_ID) == 2
    assert (store.count_embeddings(DOC_ID), store.count_embeddings(OTHER_ID)) == (0, 1)


def test_delete_waits_for_a_processing_document(mongo):
    store = PartnerTenantStore(mongo, "acme")
    store.documents.insert_one({**PARTNER_DOC, "embeddingStatus": "processing"})
    store.embeddings.insert_one(row(0))
    with pytest.raises(AppError) as caught:
        store.delete_embeddings(DOC_ID)
    assert (caught.value.status_code, caught.value.code) == (409, "document_processing")
    assert store.count_embeddings(DOC_ID) == 1


# --- figure_summaries ---


def test_figure_summaries_are_namespaced_by_tenant(mongo):
    acme, toast = PartnerTenantStore(mongo, "acme"), PartnerTenantStore(mongo, "toast")
    acme.cache_summary("k1", {"summary": "Acme's wiring diagram."})
    acme.cache_summary("k1", {"summary": "ignored: the first writer wins"})
    assert acme.cached_summaries(["k1", "k2"]) == {"k1": "Acme's wiring diagram."}
    assert toast.cached_summaries(["k1"]) == {}
    [stored] = mongo["TAMARA"]["figure_summaries"].find()
    assert (stored["_id"], stored["tenant_id"]) == ("acme:k1", "acme")
