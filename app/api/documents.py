"""Ingest intake, job polling, document reads and DELETE; every route needs the ingest scope."""

import hashlib
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Path, Response, UploadFile

from app.api.deps import ClientTagDep, JobsDep, RequestIdDep, SettingsDep, StoreDep, require_scope
from app.config import config_fingerprint
from app.errors import AppError, source_busy, source_not_found, source_project_mismatch
from app.rag.usage import job_usage_block
from app.schemas import (
    ID_PATTERN,
    JOB_ID_PATTERN,
    DeleteResponse,
    DocumentResponse,
    ErrorResponse,
    IngestAccepted,
    IngestUnchanged,
    JobResponse,
)
from app.storage import document_reader
from app.storage.mongo_store import BUSY_STATUSES
from app.validation.uploads import validate_upload

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["documents"],
    dependencies=[Depends(require_scope("ingest"))],
    responses={status: {"model": ErrorResponse} for status in (401, 403, 422)},
)

SourceId = Annotated[str, Path(pattern=ID_PATTERN)]
JobId = Annotated[str, Path(pattern=JOB_ID_PATTERN)]


@router.post("/documents/ingest", status_code=202)
def ingest_document(
    response: Response,
    file: Annotated[UploadFile, File()],
    project_id: Annotated[str, Form(pattern=ID_PATTERN)],
    store: StoreDep,
    settings: SettingsDep,
    jobs: JobsDep,
    client_tag: ClientTagDep,
    request_id: RequestIdDep,
    source_id: Annotated[str | None, Form(pattern=ID_PATTERN)] = None,
    force: Annotated[bool, Form()] = False,
) -> IngestAccepted | IngestUnchanged:
    """Validate the upload (§5.1), then queue an ingest job (§3.8 A), or answer 200 when the
    identical file is already live under the same configuration (§3.8 C)."""
    upload = validate_upload(file.filename, file.file, settings)
    try:
        sid = source_id or hashlib.sha256(f"{project_id}:{upload.file_hash}".encode()).hexdigest()[:24]
        source = store.get_source(sid)
        if source is not None and source["project_id"] != project_id:
            raise source_project_mismatch(sid)
        if source is not None and source["status"] in BUSY_STATUSES:
            # Before the unchanged rule: the live file may be about to be replaced by the busy job.
            raise source_busy(sid)
        fingerprint = config_fingerprint(settings)
        if source is not None and not force and store.is_unchanged(source, upload.file_hash, fingerprint):
            response.status_code = 200
            return IngestUnchanged(source_id=sid)

        job_id = uuid.uuid4().hex
        pre_image = store.lock_source(sid, project_id, job_id)
        created = queued = False
        try:
            storage_ref, created = document_reader.store_upload(
                upload.path, settings.upload_dir, sid, upload.file_hash, upload.suffix
            )
            store.insert_job(
                job_id,
                kind="ingest",
                source_id=sid,
                project_id=project_id,
                file={
                    "filename": upload.filename,
                    "file_type": upload.file_type,
                    "mime_type": upload.mime_type,
                    "size_bytes": upload.size_bytes,
                    "file_hash": upload.file_hash,
                    "storage_ref": storage_ref,
                },
                options={"force": force, "max_vision_calls": settings.max_vision_calls_per_ingest},
                client_tag=client_tag,
                request_id=request_id,
            )
            queued = True
            jobs.submit(job_id)
        except Exception as exc:
            # §3.8 A8: release the lock exactly as found, drop a file this request created and fail
            # a job that could not be scheduled.
            store.unlock_source(sid, job_id, pre_image)
            if created:
                document_reader.remove_file(storage_ref)
            if queued:
                error = {"type": type(exc).__name__, "message": "The job could not be scheduled."}
                store.finish_job(job_id, "failed", error=error)
            raise
    finally:
        upload.path.unlink(missing_ok=True)

    logger.info("Queued ingest job %s for source %s (request_id=%s)", job_id, sid, request_id)
    poll_url = f"/api/v1/jobs/{job_id}"
    response.headers["Location"] = poll_url
    return IngestAccepted(job_id=job_id, source_id=sid, poll_url=poll_url)


@router.get("/jobs/{job_id}")
def get_job(job_id: JobId, store: StoreDep) -> JobResponse:
    job = store.get_job(job_id)
    if job is None:
        raise AppError(404, "job_not_found", f"Job '{job_id}' was not found.")
    usage = job_usage_block(store.job_usage(job_id))
    return JobResponse.model_validate(job | {"job_id": job["_id"], "usage": usage})


@router.get("/documents/{source_id}")
def get_document(source_id: SourceId, store: StoreDep) -> DocumentResponse:
    source = store.get_source(source_id)
    if source is None:
        raise source_not_found(source_id)
    return DocumentResponse.model_validate(source | {"source_id": source["_id"]})


@router.delete("/documents/{source_id}")
def delete_document(source_id: SourceId, store: StoreDep, settings: SettingsDep) -> DeleteResponse:
    """§3.8 D: hide the source, cancel a queued job, remove rows and files, then the source itself."""
    job_cancelled = store.begin_delete(source_id)
    chunks_deleted, parents_deleted = store.purge_source_rows(source_id)
    document_reader.remove_source_files(settings.upload_dir, source_id)
    store.finish_delete(source_id)
    return DeleteResponse(
        source_id=source_id,
        deleted=True,
        job_cancelled=job_cancelled,
        chunks_deleted=chunks_deleted,
        parents_deleted=parents_deleted,
    )
