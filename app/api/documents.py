"""Ingest (upload or URL), document status and DELETE; every route needs an ingest API key.

Both ingest routes are synchronous: they answer 201 once the document's rows are in
document_vector_embeddings, through the same ingest_document path the BullMQ worker runs.
"""

import logging
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Path, Query, UploadFile

from app.api.deps import AIDep, ClientTagDep, MongoDep, RequestIdDep, SettingsDep, require_ingest_key
from app.config import Settings
from app.rag.openai_client import AIClient
from app.rag.partner_pipeline import ingest_document, tenant_store
from app.rag.usage import UsageContext
from app.schemas import (
    DEFAULT_TENANT,
    OBJECT_ID_PATTERN,
    DeleteResponse,
    DocumentResponse,
    ErrorResponse,
    IngestResponse,
    IngestUrlRequest,
)
from app.storage.partner_store import TENANT_ID_PATTERN
from app.validation.uploads import ValidatedUpload, validate_upload, validate_url

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["documents"],
    dependencies=[Depends(require_ingest_key)],
    responses={status: {"model": ErrorResponse} for status in (400, 401, 404, 409, 500)},
)

DocumentId = Annotated[str, Path(pattern=OBJECT_ID_PATTERN)]
TenantQuery = Annotated[str, Query(pattern=TENANT_ID_PATTERN)]


@router.post("/ingest", status_code=201)
def ingest_upload(
    file: Annotated[UploadFile, File()],
    document_id: Annotated[str, Form(pattern=OBJECT_ID_PATTERN)],
    settings: SettingsDep,
    mongo: MongoDep,
    ai: AIDep,
    request_id: RequestIdDep,
    client_tag: ClientTagDep,
    tenant_id: Annotated[str, Form(pattern=TENANT_ID_PATTERN)] = DEFAULT_TENANT,
    force: Annotated[bool, Form()] = False,
    max_vision_calls: Annotated[int | None, Form(ge=0)] = None,
) -> IngestResponse:
    """Validate an uploaded file and embed it into document_vector_embeddings."""
    ctx = UsageContext(project_id=tenant_id, source_id=document_id, request_id=request_id, client_tag=client_tag)
    load = lambda: validate_upload(file.filename, file.file, settings)  # noqa: E731
    return _ingest(load, document_id, tenant_id, force, max_vision_calls, settings=settings, mongo=mongo, ai=ai, ctx=ctx)


@router.post("/ingest-url", status_code=201)
def ingest_from_url(
    body: IngestUrlRequest,
    settings: SettingsDep,
    mongo: MongoDep,
    ai: AIDep,
    request_id: RequestIdDep,
    client_tag: ClientTagDep,
) -> IngestResponse:
    """Download a public HTTPS file (S3_ALLOWED_HOSTS), validate it and embed it."""
    ctx = UsageContext(project_id=body.tenant_id, source_id=body.document_id, request_id=request_id, client_tag=client_tag)
    load = lambda: validate_url(body.url, settings)  # noqa: E731
    return _ingest(
        load, body.document_id, body.tenant_id, body.force, body.max_vision_calls, settings=settings, mongo=mongo, ai=ai, ctx=ctx
    )


@router.get("/{document_id}")
def get_document(
    document_id: DocumentId, settings: SettingsDep, mongo: MongoDep, tenant_id: TenantQuery = DEFAULT_TENANT
) -> DocumentResponse:
    """The partner document's embedding status and its number of rows; 404 when it is missing or deleted."""
    store = tenant_store(mongo, tenant_id, settings)
    doc = store.read_document(document_id)
    return DocumentResponse(
        document_id=document_id,
        tenant_id=tenant_id,
        embedding_status=doc.get("embeddingStatus"),
        document_parsed_status=doc.get("documentParsedStatus"),
        embedding_skip_reason=doc.get("embeddingSkipReason"),
        chunks=store.count_embeddings(document_id),
    )


@router.delete("/{document_id}")
def delete_document(
    document_id: DocumentId, settings: SettingsDep, mongo: MongoDep, tenant_id: TenantQuery = DEFAULT_TENANT
) -> DeleteResponse:
    """Remove the document's rows (409 while it is processing); repeating it is harmless."""
    deleted = tenant_store(mongo, tenant_id, settings).delete_embeddings(document_id)
    logger.info("Deleted %d rows of document %s (tenant %s)", deleted, document_id, tenant_id)
    return DeleteResponse(document_id=document_id, tenant_id=tenant_id, chunks_deleted=deleted)


def _ingest(
    load: Callable[[], ValidatedUpload],
    document_id: str,
    tenant_id: str,
    force: bool,
    max_vision_calls: int | None,
    *,
    settings: Settings,
    mongo: object,
    ai: AIClient,
    ctx: UsageContext,
) -> IngestResponse:
    """409 rules first (claim), then the shared ingest path."""
    store = tenant_store(mongo, tenant_id, settings)
    store.claim(document_id, force=force)
    summary = ingest_document(
        load, document_id=document_id, store=store, ai=ai, settings=settings, ctx=ctx, max_vision_calls=max_vision_calls
    )
    logger.info("Embedded document %s (tenant %s): %d rows", document_id, tenant_id, summary.chunks_created)
    return IngestResponse.model_validate(summary, from_attributes=True)
