"""PLAN.md §3.8 D: DELETE hides the source first, cancels a queued job, removes rows and files."""

from concurrent.futures import Executor
from unittest.mock import Mock

import pytest

from app.storage.mongo_store import utcnow
from factories import INGEST_HEADERS, pdf_bytes


@pytest.fixture
def executor():
    """Delete tests: accepted jobs stay queued."""
    return Mock(spec=Executor)


def delete(client, source_id):
    return client.delete(f"/api/v1/documents/{source_id}", headers=INGEST_HEADERS)


def test_delete_queued_source_cancels_its_job_and_removes_everything(client, db, upload_dir):
    job_id = client.post(
        "/api/v1/documents/ingest",
        headers=INGEST_HEADERS,
        data={"project_id": "demo", "source_id": "doc-pdf-1"},
        files={"file": ("sample.pdf", pdf_bytes())},
    ).json()["job_id"]
    db.chunks.insert_many([{"source_id": "doc-pdf-1", "ingest_id": "v0"} for _ in range(3)])
    db.parents.insert_many([{"source_id": "doc-pdf-1", "ingest_id": "v0"} for _ in range(2)])
    db.chunks.insert_one({"source_id": "another-source", "ingest_id": "v0"})

    response = delete(client, "doc-pdf-1")
    assert response.status_code == 200
    assert response.json() == {
        "source_id": "doc-pdf-1",
        "deleted": True,
        "job_cancelled": True,
        "chunks_deleted": 3,
        "parents_deleted": 2,
    }
    job = db.jobs.find_one({"_id": job_id})
    assert job["status"] == "cancelled"
    assert job["finished_at"] is not None
    assert db.sources.count_documents({}) == 0
    assert db.parents.count_documents({}) == 0
    assert db.chunks.count_documents({}) == 1  # other sources are untouched
    assert not (upload_dir / "doc-pdf-1").exists()

    again = delete(client, "doc-pdf-1")
    assert again.status_code == 404
    assert again.json()["error"]["code"] == "source_not_found"


def test_delete_ready_source_leaves_its_finished_job_alone(client, db):
    now = utcnow()
    db.sources.insert_one(
        {
            "_id": "doc-1",
            "project_id": "demo",
            "status": "ready",
            "current_job_id": "j0",
            "active_ingest_id": "j0",
            "created_at": now,
            "updated_at": now,
        }
    )
    db.jobs.insert_one({"_id": "j0", "status": "succeeded"})
    response = delete(client, "doc-1")
    assert response.status_code == 200
    assert response.json()["job_cancelled"] is False
    assert db.jobs.find_one({"_id": "j0"})["status"] == "succeeded"
    assert db.sources.count_documents({}) == 0


@pytest.mark.parametrize("status", ["processing", "deleting"])
def test_delete_busy_source_is_409(client, db, status):
    db.sources.insert_one({"_id": "doc-1", "project_id": "demo", "status": status})
    response = delete(client, "doc-1")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "source_busy"
    assert db.sources.find_one({"_id": "doc-1"})["status"] == status


@pytest.mark.parametrize(
    ("source_id", "status", "code"), [("unknown", 404, "source_not_found"), ("bad.id", 422, "validation_error")]
)
def test_delete_unknown_or_malformed(client, source_id, status, code):
    response = delete(client, source_id)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
