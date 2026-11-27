"""Startup recovery (PLAN.md §3.8 F): a restarted app finishes or undoes whatever a crash left, before
serving. A crash is a BaseException raised inside a job, which nothing in the worker catches."""

import hashlib
from concurrent.futures import Executor
from unittest.mock import Mock

import pytest

from factories import INGEST_HEADERS, report_pdf_bytes
from fake_openai import embed_inputs, text_response

REPORT = report_pdf_bytes()
CHANGED = report_pdf_bytes("Revenue fell in every region this quarter.")
INTERRUPTED = {"type": "Interrupted", "message": "The service restarted while this job was running."}


class Crash(BaseException):
    """The process dying mid-job."""


def ingest(client, content):
    return client.post(
        "/api/v1/documents/ingest",
        headers=INGEST_HEADERS,
        data={"project_id": "demo", "source_id": "doc-pdf-1"},
        files={"file": ("report.pdf", content)},
    )


def file_of(content):
    return f"{hashlib.sha256(content).hexdigest()}.pdf"


def stored_files(upload_dir):
    return sorted(path.name for path in upload_dir.rglob("*") if path.is_file())


@pytest.fixture
def live(client, fake_openai):
    """The ingest_id of a ready source whose live version is REPORT."""
    fake_openai.results = [text_response("One."), text_response("Two."), embed_inputs]
    return ingest(client, REPORT).json()["job_id"]


@pytest.fixture
def queued_client(make_client):
    """An app whose executor never runs jobs: they stay queued until a restart."""
    return make_client(executor=Mock(spec=Executor))


def crash_at(queued_client, fake_openai, monkeypatch, step):
    """Queue CHANGED, then run its job until store.<step> kills the process."""
    job_id = ingest(queued_client, CHANGED).json()["job_id"]
    monkeypatch.setattr(queued_client.app.state.store, step, Mock(side_effect=Crash))
    fake_openai.results = [embed_inputs]  # the live ingest cached both figure summaries
    with pytest.raises(Crash):
        queued_client.app.state.jobs.run_job(job_id)
    return job_id


def test_running_before_the_flip_is_rolled_back(live, queued_client, make_client, db, fake_openai, monkeypatch, upload_dir):
    job_id = crash_at(queued_client, fake_openai, monkeypatch, "insert_parents")
    assert db.chunks.count_documents({"ingest_id": job_id}) == 5  # half a version was written

    make_client()  # restart

    job = db.jobs.find_one({"_id": job_id})
    assert (job["status"], job["error"]) == ("failed", INTERRUPTED)
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["active_ingest_id"], source["last_error"]) == ("failed", live, INTERRUPTED)
    assert {row["ingest_id"] for row in [*db.parents.find(), *db.chunks.find()]} == {live}
    assert stored_files(upload_dir) == [file_of(REPORT)]


def test_running_after_the_flip_is_finished(live, queued_client, make_client, db, fake_openai, monkeypatch, upload_dir):
    job_id = crash_at(queued_client, fake_openai, monkeypatch, "delete_stale")
    assert db.sources.find_one({"_id": "doc-pdf-1"})["active_ingest_id"] == job_id  # live, not cleaned

    make_client()

    job = db.jobs.find_one({"_id": job_id})
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (job["status"], source["status"], source["active_ingest_id"]) == ("succeeded", "ready", job_id)
    assert job["counts"] == source["counts"]
    assert {row["ingest_id"] for row in [*db.parents.find(), *db.chunks.find()]} == {job_id}
    assert stored_files(upload_dir) == [file_of(CHANGED)]


def test_a_job_claimed_but_never_started_is_rolled_back(queued_client, make_client, db, upload_dir):
    job_id = ingest(queued_client, REPORT).json()["job_id"]
    queued_client.app.state.store.claim_job(job_id)  # the process died right after the claim

    make_client()

    assert db.jobs.find_one({"_id": job_id})["status"] == "failed"
    source = db.sources.find_one({"_id": "doc-pdf-1"})
    assert (source["status"], source["active_ingest_id"]) == ("failed", None)  # unlocked
    assert stored_files(upload_dir) == []


def test_a_running_job_whose_source_is_gone_is_failed(queued_client, make_client, db, upload_dir):
    job_id = ingest(queued_client, REPORT).json()["job_id"]
    queued_client.app.state.store.claim_job(job_id)
    db.sources.delete_one({"_id": "doc-pdf-1"})

    make_client()

    assert db.jobs.find_one({"_id": job_id})["error"] == INTERRUPTED
    assert stored_files(upload_dir) == []


def test_an_interrupted_delete_is_completed(live, client, make_client, db, upload_dir):
    client.app.state.store.begin_delete("doc-pdf-1")  # the process died right after D1

    make_client()

    assert db.sources.count_documents({}) == db.parents.count_documents({}) == db.chunks.count_documents({}) == 0
    assert stored_files(upload_dir) == []


def test_queued_jobs_are_resubmitted_and_run(queued_client, make_client, db, fake_openai):
    job_id = ingest(queued_client, REPORT).json()["job_id"]
    fake_openai.results = [text_response("One."), text_response("Two."), embed_inputs]

    make_client()  # the default executor runs the resubmitted job at once

    assert db.jobs.find_one({"_id": job_id})["status"] == "succeeded"
    assert db.sources.find_one({"_id": "doc-pdf-1"})["active_ingest_id"] == job_id
