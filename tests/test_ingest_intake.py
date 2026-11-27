"""PLAN.md §3.8 A and C: durable intake, the project-scoped source lock on mongomock 4.3.0, rollback."""

import hashlib
from concurrent.futures import Executor
from unittest.mock import Mock

import pytest
from pymongo.errors import DuplicateKeyError

from app.config import config_fingerprint
from app.errors import AppError
from app.storage import document_reader
from app.storage.mongo_store import MongoStore, utcnow
from factories import INGEST_HEADERS, pdf_bytes

INGEST_URL = "/api/v1/documents/ingest"
PDF = pdf_bytes()
PDF_HASH = hashlib.sha256(PDF).hexdigest()
LIVE_JOB = "a" * 32


@pytest.fixture
def executor():
    """Intake tests: accepted jobs stay queued (tests/test_ingest_job.py runs them)."""
    return Mock(spec=Executor)


def ingest(client, *, project_id="demo", source_id="doc-pdf-1", headers=None, **fields):
    data = {"project_id": project_id, **fields}
    if source_id is not None:
        data["source_id"] = source_id
    return client.post(
        INGEST_URL, headers={**INGEST_HEADERS, **(headers or {})}, data=data, files={"file": ("sample.pdf", PDF)}
    )


def stored_files(upload_dir):
    return sorted(path for path in upload_dir.rglob("*") if path.is_file())


def seed_live_source(db, settings, *, live_chunks=1):
    """A source whose active version is exactly PDF, as a finished ingest (Slice 3) leaves it."""
    now = utcnow()
    db.sources.insert_one(
        {
            "_id": "doc-pdf-1",
            "project_id": "demo",
            "status": "ready",
            "current_job_id": LIVE_JOB,
            "active_ingest_id": LIVE_JOB,
            "file_hash": PDF_HASH,
            "config_fingerprint": config_fingerprint(settings),
            "counts": {"chunks": 1},
            "created_at": now,
            "updated_at": now,
            "ingested_at": now,
        }
    )
    if live_chunks:
        db.chunks.insert_many([{"source_id": "doc-pdf-1", "ingest_id": LIVE_JOB} for _ in range(live_chunks)])


# --- intake over HTTP ---


def test_ingest_queues_a_durable_job(client, db, upload_dir):
    response = ingest(client, headers={"X-Client-Tag": "pytest"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    poll_url = f"/api/v1/jobs/{job_id}"
    assert response.json() == {"job_id": job_id, "source_id": "doc-pdf-1", "status": "queued", "poll_url": poll_url}
    assert response.headers["Location"] == poll_url

    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["project_id"], source["status"], source["current_job_id"], source["active_ingest_id"]) == (
        "demo",
        "queued",
        job_id,
        None,
    )

    stored = upload_dir / "doc-pdf-1" / f"{PDF_HASH}.pdf"
    job = db.jobs.find_one({"_id": job_id})
    assert (job["kind"], job["status"], job["client_tag"]) == ("ingest", "queued", "pytest")
    assert job["options"] == {"force": False, "max_vision_calls": 100}
    assert job["file"] == {
        "filename": "sample.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "size_bytes": len(PDF),
        "file_hash": PDF_HASH,
        "storage_ref": {"kind": "local", "path": stored.as_posix()},
    }
    assert stored_files(upload_dir) == [stored]  # the temp file was moved, nothing else is left
    assert stored.read_bytes() == PDF


def test_malformed_client_tag_is_dropped(client, db):
    job_id = ingest(client, headers={"X-Client-Tag": "Not Valid!"}).json()["job_id"]
    assert db.jobs.find_one({"_id": job_id})["client_tag"] is None


def test_job_and_document_reads_never_expose_storage_ref(client):
    job_id = ingest(client).json()["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}", headers=INGEST_HEADERS)
    assert job.status_code == 200
    assert job.json()["status"] == "queued"
    assert job.json()["file"] == {"filename": "sample.pdf", "file_type": "pdf", "size_bytes": len(PDF), "file_hash": PDF_HASH}
    assert job.json()["created_at"].endswith("Z")
    assert "storage_ref" not in job.text

    document = client.get("/api/v1/documents/doc-pdf-1", headers=INGEST_HEADERS)
    assert document.status_code == 200
    body = document.json()
    assert (body["status"], body["active_ingest_id"], body["current_job_id"]) == ("queued", None, job_id)
    assert "storage_ref" not in document.text


@pytest.mark.parametrize(
    ("url", "status", "code"),
    [
        ("/api/v1/jobs/" + "f" * 32, 404, "job_not_found"),
        ("/api/v1/jobs/not-a-job-id", 422, "validation_error"),
        ("/api/v1/documents/unknown-source", 404, "source_not_found"),
        ("/api/v1/documents/bad.id", 422, "validation_error"),
    ],
)
def test_unknown_or_malformed_ids(client, url, status, code):
    response = client.get(url, headers=INGEST_HEADERS)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_derived_source_id_is_deterministic(client):
    expected = hashlib.sha256(f"demo:{PDF_HASH}".encode()).hexdigest()[:24]
    assert ingest(client, source_id=None).json()["source_id"] == expected
    again = ingest(client, source_id=None)  # same project and bytes: same source, still queued
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "source_busy"


def test_second_ingest_of_a_queued_source_is_busy(client, db):
    first_job = ingest(client).json()["job_id"]
    response = ingest(client)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "source_busy"
    assert db.jobs.count_documents({}) == 1
    assert db.sources.find_one({"_id": "doc-pdf-1"})["current_job_id"] == first_job


def test_other_project_cannot_take_a_source(client, db, upload_dir):
    ingest(client)
    before = (list(db.sources.find()), list(db.jobs.find()), stored_files(upload_dir))
    response = ingest(client, project_id="other-project")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "source_project_mismatch"
    assert (list(db.sources.find()), list(db.jobs.find()), stored_files(upload_dir)) == before


def test_identical_live_file_is_unchanged(client, db, upload_dir):
    seed_live_source(db, client.app.state.settings)
    response = ingest(client)
    assert response.status_code == 200
    assert response.json() == {"job_id": None, "source_id": "doc-pdf-1", "status": "unchanged"}
    assert db.jobs.count_documents({}) == 0
    assert db.sources.find_one({"_id": "doc-pdf-1"})["status"] == "ready"
    assert stored_files(upload_dir) == []


def test_project_mismatch_wins_over_the_unchanged_rule(client, db):
    seed_live_source(db, client.app.state.settings)
    response = ingest(client, project_id="other-project")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "source_project_mismatch"


def test_force_requeues_a_live_source_and_keeps_it_queryable(client, db):
    seed_live_source(db, client.app.state.settings)
    response = ingest(client, force="true")
    assert response.status_code == 202
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["current_job_id"], source["active_ingest_id"]) == (
        "queued",
        response.json()["job_id"],
        LIVE_JOB,  # the live version stays queryable until a worker flips it
    )


def test_incomplete_live_version_is_reingested(client, db):
    seed_live_source(db, client.app.state.settings, live_chunks=0)
    assert ingest(client).status_code == 202


# --- rollback (§3.8 A8) ---


def test_failed_move_rolls_back_a_new_source(make_client, db, upload_dir, monkeypatch):
    client = make_client(raise_server_exceptions=False)

    def disk_full(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(document_reader, "store_upload", disk_full)
    assert ingest(client).status_code == 500
    assert db.sources.count_documents({}) == 0
    assert db.jobs.count_documents({}) == 0
    assert stored_files(upload_dir) == []


def test_failed_job_insert_restores_the_pre_image(make_client, db, upload_dir, monkeypatch):
    client = make_client(raise_server_exceptions=False)
    now = utcnow()
    db.sources.insert_one(
        {
            "_id": "doc-pdf-1",
            "project_id": "demo",
            "status": "failed",
            "current_job_id": "j0",
            "active_ingest_id": None,
            "created_at": now,
            "updated_at": now,
        }
    )
    before = db.sources.find_one({"_id": "doc-pdf-1"})

    def insert_fails(*_args, **_kwargs):
        raise RuntimeError("insert failed")

    monkeypatch.setattr(client.app.state.store, "insert_job", insert_fails)
    assert ingest(client).status_code == 500
    assert db.sources.find_one({"_id": "doc-pdf-1"}) == before
    assert stored_files(upload_dir) == []  # the file this request moved in was removed again


def test_unschedulable_job_is_failed_and_the_lock_released(make_client, db, upload_dir, monkeypatch):
    client = make_client(raise_server_exceptions=False)

    def shut_down(_job_id):
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(client.app.state.jobs, "submit", shut_down)
    assert ingest(client).status_code == 500
    job = db.jobs.find_one()
    assert (job["status"], job["error"]) == (
        "failed",
        {"type": "RuntimeError", "message": "The job could not be scheduled."},
    )
    assert db.sources.count_documents({}) == 0  # the source this request created is gone again
    assert stored_files(upload_dir) == []


def test_accepted_job_is_submitted_with_the_intake_request_id(client, db):
    response = ingest(client, headers={"X-Request-ID": "req-intake-1"})
    job_id = response.json()["job_id"]
    client.app.state.jobs.executor.submit.assert_called_once_with(client.app.state.jobs.run_job, job_id)
    assert db.jobs.find_one({"_id": job_id})["request_id"] == "req-intake-1"


# --- source lock parity on mongomock 4.3.0 (Atlas is authoritative: Postman 1.6 / 1.6b) ---


@pytest.fixture
def store(db):
    return MongoStore(db)


def test_lock_creates_a_new_source(store, db):
    assert store.lock_source("s1", "demo", "j1") is None
    assert db.sources.find_one({"_id": "s1"})["status"] == "queued"


def test_lock_takes_an_idle_source_and_returns_its_pre_image(store, db):
    db.sources.insert_one({"_id": "s1", "project_id": "demo", "status": "ready", "current_job_id": "j0"})
    pre_image = store.lock_source("s1", "demo", "j1")
    assert (pre_image["status"], pre_image["current_job_id"]) == ("ready", "j0")
    assert db.sources.find_one({"_id": "s1"})["current_job_id"] == "j1"


@pytest.mark.parametrize("status", ["queued", "processing", "deleting"])
def test_lock_refuses_a_busy_source(store, db, status):
    db.sources.insert_one({"_id": "s1", "project_id": "demo", "status": status, "current_job_id": "j0"})
    with pytest.raises(AppError) as excinfo:
        store.lock_source("s1", "demo", "j1")
    assert (excinfo.value.status_code, excinfo.value.code) == (409, "source_busy")
    assert db.sources.find_one({"_id": "s1"})["current_job_id"] == "j0"


@pytest.mark.parametrize("status", ["ready", "queued"])
def test_lock_refuses_another_project(store, db, status):
    db.sources.insert_one({"_id": "s1", "project_id": "demo", "status": status})
    with pytest.raises(AppError) as excinfo:
        store.lock_source("s1", "other-project", "j1")
    assert (excinfo.value.status_code, excinfo.value.code) == (409, "source_project_mismatch")
    assert db.sources.find_one({"_id": "s1"})["project_id"] == "demo"


def test_mongomock_raises_duplicate_key_on_insert(db):
    # The lock's insert path (A4b/A4c) relies on this; no mongomock divergence found in 4.3.0.
    db.sources.insert_one({"_id": "s1"})
    with pytest.raises(DuplicateKeyError):
        db.sources.insert_one({"_id": "s1"})


# --- local storage ---


def test_store_upload_keeps_an_identical_file(upload_dir):
    first = document_reader.new_temp_path(upload_dir)
    first.write_bytes(b"same bytes")
    ref, created = document_reader.store_upload(first, upload_dir, "s1", "h1", ".pdf")
    second = document_reader.new_temp_path(upload_dir)
    second.write_bytes(b"same bytes")
    assert document_reader.store_upload(second, upload_dir, "s1", "h1", ".pdf") == (ref, False)
    assert created is True
    assert not first.exists() and not second.exists()


def test_fetch_to_path_serves_local_originals_only(client, db, upload_dir):
    job_id = ingest(client).json()["job_id"]
    ref = db.jobs.find_one({"_id": job_id})["file"]["storage_ref"]
    assert document_reader.fetch_to_path(ref, upload_dir).read_bytes() == PDF
    with pytest.raises(ValueError):
        document_reader.fetch_to_path({"kind": "s3", "bucket": "b", "key": "k"}, upload_dir)
    with pytest.raises(ValueError):
        document_reader.fetch_to_path({"kind": "local", "path": (upload_dir.parent / "outside.pdf").as_posix()}, upload_dir)
    with pytest.raises(FileNotFoundError):
        document_reader.fetch_to_path({"kind": "local", "path": (upload_dir / "doc-pdf-1" / "gone.pdf").as_posix()}, upload_dir)
