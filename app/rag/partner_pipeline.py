"""The extraction and embedding plugin: one file in, flat chunks out, as rows of the partner's
`document_vector_embeddings` collection.

ingest_document is the single ingest path behind both HTTP ingest routes (app/api/documents.py)
and the BullMQ worker (app/worker.py). extract_partner_chunks and embed_partner_chunks never
touch MongoDB themselves: PartnerTenantStore (app/storage/partner_store.py) owns persistence and
is also the tenant's figure_summaries cache.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bson import ObjectId

from app.config import Settings
from app.errors import AppError
from app.extractors import EXTRACT
from app.extractors.base import ExtractedTable, ExtractedText, FigureCandidate
from app.rag import chunking
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext, usage_block
from app.rag.vision import Described, figure_counts, figure_skips, summarize_figures, transcribe_pages
from app.storage.partner_store import PartnerTenantStore, is_permanent_skip
from app.validation.uploads import ValidatedUpload

logger = logging.getLogger(__name__)

# Flat retrieval has no parents to widen a hit, so each chunk carries more context than a child.
PARTNER_PROSE_CHARS = 2000  # header line included
PARTNER_PROSE_OVERLAP = 250
PARTNER_TABLE_CHARS = 3500  # whole rows only; a single longer row stays whole
KIND_ORDER = {"text": 0, "table": 1, "figure": 2}


@dataclass(frozen=True)
class PartnerChunk:
    chunk_number: int  # 0-based, in reading order
    chunk_data: str  # the embedded text
    content_type: str  # text | table | figure
    page: int  # the unit: page number, or 1 for a standalone image
    locator: dict


@dataclass
class PartnerExtractionResult:
    chunks: list[PartnerChunk]
    counts: dict[str, Any]
    skips: dict[str, Any]
    warnings: list[str]


@dataclass(frozen=True)
class IngestSummary:
    """What one ingest wrote and spent: the HTTP 201 body and the BullMQ job's return value."""

    document_id: str
    tenant_id: str
    chunks_created: int
    counts: dict[str, Any]
    skips: dict[str, Any]
    warnings: list[str]
    usage: dict[str, Any]


def tenant_store(mongo_client: Any, tenant_id: str, settings: Settings) -> PartnerTenantStore:
    """The tenant's partner collections: inside MONGODB_DB unless PARTNER_USE_TENANT_DB is true."""
    return PartnerTenantStore(
        mongo_client, tenant_id, db_name=settings.mongodb_db, use_tenant_db=settings.partner_use_tenant_db
    )


def ingest_document(
    load: Callable[[], ValidatedUpload],
    *,
    document_id: str,
    store: PartnerTenantStore,
    ai: AIClient,
    settings: Settings,
    ctx: UsageContext,
    max_vision_calls: int | None = None,
) -> IngestSummary:
    """Load the file (`load` validates an upload or downloads and validates a URL), extract it,
    transcribe scanned pages and summarise figures (cached per tenant), embed the chunks and
    replace the document's rows. The document is marked processing first, then done (the
    commit), skipped (a 4xx: the file or URL is refused, or nothing could be extracted) or failed
    (anything else: retryable). The validated temp file is always removed."""
    store.read_document(document_id)  # 400 invalid id, 404 missing or deleted: nothing is marked
    store.mark_processing(document_id)
    try:
        upload = load()
        try:
            result = extract_partner_chunks(
                upload.path,
                upload.filename,
                upload.file_type,
                settings=settings,
                ai=ai,
                ctx=ctx,
                cache_store=store,
                max_vision_calls=max_vision_calls,
            )
        finally:
            upload.path.unlink(missing_ok=True)
        if not result.chunks:
            raise AppError(400, "empty_extraction", "No text, table or figure could be extracted from the file.")
        docs = embed_partner_chunks(result.chunks, document_id=document_id, ai=ai, ctx=ctx)
        store.commit_embeddings(document_id, docs)
    except Exception as exc:
        _record_failure(store, document_id, exc)
        raise
    usage = usage_block(ctx.records)
    return IngestSummary(document_id, store.tenant_id, len(docs), result.counts, result.skips, result.warnings, usage)


def _record_failure(store: PartnerTenantStore, document_id: str, exc: Exception) -> None:
    """Mark the document skipped (permanent) or failed (retryable). A database that is down as
    well must not hide the original error, so this logs and never raises."""
    try:
        if is_permanent_skip(exc):
            store.mark_skipped(document_id, exc.code)
        else:
            store.mark_failed(document_id)
    except Exception:
        logger.exception("Could not record the failure of document %s", document_id)


def extract_partner_chunks(
    path: Path,
    filename: str,
    file_type: str,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    cache_store: Any = None,
    max_vision_calls: int | None = None,
    max_ocr_pages: int | None = None,
) -> PartnerExtractionResult:
    """Extract, transcribe scanned pages, summarise figures (largest first) and cut flat chunks.
    `cache_store` (cached_summaries, cache_summary) shares figure_summaries; the caps default to
    MAX_VISION_CALLS_PER_INGEST and MAX_OCR_PAGES_PER_INGEST."""
    extraction = EXTRACT[file_type](path, filename, settings)
    warnings = list(extraction.warnings)
    ocr_cap = settings.max_ocr_pages_per_ingest if max_ocr_pages is None else max_ocr_pages
    vision_cap = settings.max_vision_calls_per_ingest if max_vision_calls is None else max_vision_calls
    shared = {"settings": settings, "ai": ai, "ctx": ctx, "cache": cache_store, "warnings": warnings}
    ocr_texts, ocr_counts = transcribe_pages(extraction.ocr_pages, path, cap=ocr_cap, **shared)
    described = summarize_figures(extraction.figures, path, file_type, cap=vision_cap, **shared)
    chunks = flat_chunks(filename, [*extraction.texts, *ocr_texts], extraction.tables, extraction.figures, described)
    by_type = Counter(chunk.content_type for chunk in chunks)
    counts = {
        "units": extraction.units,
        "chunks": len(chunks),
        "by_type": {kind: by_type[kind] for kind in KIND_ORDER},
        "figures": figure_counts(extraction, described),
        "ocr": ocr_counts,
    }
    return PartnerExtractionResult(chunks, counts, figure_skips(extraction.skips), warnings)


def flat_chunks(
    filename: str,
    texts: list[ExtractedText],
    tables: list[ExtractedTable],
    figures: list[FigureCandidate],
    described: list[Described],
) -> list[PartnerChunk]:
    """Every chunk in reading order: by unit, then text, table, figure (extraction order within)."""
    pieces = [(item.unit, "text", item.locator, data) for item in texts for data in _prose(filename, item)]
    pieces += [(table.unit, "table", table.locator, data) for table in tables for data in _table(table)]
    pieces += [
        (figure.unit, "figure", figure.locator, _figure(filename, figure, summary))
        for figure, (_, summary, _) in zip(figures, described, strict=True)
    ]
    pieces.sort(key=lambda piece: (piece[0], KIND_ORDER[piece[1]]))
    return [PartnerChunk(number, data, kind, unit, locator) for number, (unit, kind, locator, data) in enumerate(pieces)]


def embed_partner_chunks(
    chunks: list[PartnerChunk], *, document_id: str, ai: AIClient, ctx: UsageContext, include_meta: bool = False
) -> list[dict[str, Any]]:
    """document_vector_embeddings rows; AIClient.embed sends 128 chunks per request with
    EMBEDDING_MODEL and checks every vector has EMBEDDING_DIMENSIONS floats."""
    vectors = ai.embed([chunk.chunk_data for chunk in chunks], ctx=ctx)
    return partner_docs(chunks, vectors, document_id=document_id, include_meta=include_meta)


def partner_docs(
    chunks: list[PartnerChunk], vectors: list[list[float]], *, document_id: str, include_meta: bool = False
) -> list[dict[str, Any]]:
    """The partner's row shape (a Mongoose model, hence `__v`). Timestamps are cut to milliseconds,
    the precision MongoDB keeps, so an export equals what a read returns. `include_meta` adds
    content_type, page and locator for evaluation."""
    now = datetime.now(UTC)
    now = now.replace(microsecond=now.microsecond // 1000 * 1000)
    docs = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        doc = {
            "_id": ObjectId(),
            "documentId": str(document_id),
            "chunkNumber": chunk.chunk_number,
            "chunkData": chunk.chunk_data,
            "chunkEmbedding": vector,
            "__v": 0,
            "createdAt": now,
            "updatedAt": now,
        }
        if include_meta:
            doc |= {"content_type": chunk.content_type, "page": chunk.page, "locator": chunk.locator}
        docs.append(doc)
    return docs


def to_partner_extended_json(docs: list[dict[str, Any]]) -> str:
    """A JSON array as MongoDB Compass and `mongoexport --jsonArray` write it (relaxed Extended
    JSON): {"$oid": ...} ids and {"$date": "YYYY-MM-DDTHH:MM:SS.mmmZ"} timestamps."""
    return json.dumps(docs, default=_extended_json, indent=2, ensure_ascii=False)


def _extended_json(value: Any) -> dict[str, str]:
    if isinstance(value, ObjectId):
        return {"$oid": str(value)}
    if isinstance(value, datetime):
        utc = value.astimezone(UTC)
        return {"$date": f"{utc:%Y-%m-%dT%H:%M:%S}.{utc.microsecond // 1000:03d}Z"}
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _prose(filename: str, item: ExtractedText) -> list[str]:
    """Windows of at most PARTNER_PROSE_CHARS, header line included, overlapping by up to
    PARTNER_PROSE_OVERLAP chars of whole pieces."""
    line = chunking.header(filename, item.locator, item.heading_path)
    windows = chunking.split_text(chunking.clean(item.text), PARTNER_PROSE_CHARS - len(line) - 1, PARTNER_PROSE_OVERLAP)
    return [f"{line}\n{window}" for window in windows]


def _table(table: ExtractedTable) -> list[str]:
    """Whole rows, at most PARTNER_TABLE_CHARS per chunk; every chunk repeats the title line, the
    header row and the separator."""
    title = f"Table ({chunking.locator_label(table.locator)}): {' '.join(table.lead_in.split())}".rstrip()
    head = "\n".join([title, chunking._row(table.header), "|" + "---|" * len(table.header)])
    rows = [chunking._row(row) for row in table.rows]
    return ["\n".join([head, *batch]) for batch in chunking._batches(rows, len(head), PARTNER_TABLE_CHARS)]


def _figure(filename: str, figure: FigureCandidate, summary: str) -> str:
    """`Figure (page n): <summary>` then the caption line; a pending or failed figure keeps its
    caption, which is never empty."""
    label = chunking.locator_label(figure.locator)
    caption = "Caption: " + (chunking.clean(figure.caption) or f"figure on {label} of {filename}")
    summary = chunking.clean(summary)
    return f"Figure ({label}): {summary}\n{caption}" if summary else f"Figure ({label}): {caption}"
