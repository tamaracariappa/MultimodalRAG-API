"""The extraction and embedding plugin: one file in, flat chunks out, as rows of the partner's
`document_vector_embeddings` collection, plus the document's summary.

Nothing here touches MongoDB: the worker (app/worker.py) runs a job's phases and
app/storage/partner_store.py owns persistence.
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bson import ObjectId

from app.config import Settings
from app.extractors import EXTRACT
from app.extractors.base import ExtractedTable, ExtractedText, FigureCandidate
from app.rag import chunking
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext
from app.rag.vision import Described, enrich, figure_counts, figure_skips

logger = logging.getLogger(__name__)

# Flat retrieval has no parents to widen a hit, so each chunk carries more context than a child.
PARTNER_PROSE_CHARS = 2000  # header line included
PARTNER_PROSE_OVERLAP = 250
PARTNER_TABLE_CHARS = 3500  # whole rows only; a single longer row stays whole
KIND_ORDER = {"text": 0, "table": 1, "figure": 2}
# A summary shorter than MIN_SUMMARY_CHARS that says one of these is a refusal, not a summary.
MIN_SUMMARY_CHARS = 120
REFUSALS = ("couldn't find", "could not find", "no information", "insufficient text", "insufficient content")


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


def document_summary(chunks: list[PartnerChunk], *, ai: AIClient, ctx: UsageContext) -> str | None:
    """documents.summary from the document's chunks, in reading order. None when the call fails for
    any reason, rate limits and timeouts included, or the answer fails usable_summary: the
    summary is optional and never fails a job."""
    text = "\n\n".join(chunk.chunk_data for chunk in chunks)
    try:
        summary = ai.summarize_document(text, ctx=ctx)
    except Exception as exc:
        logger.warning("Document %s: no summary (%s); documents.summary left as it is", ctx.document_id, type(exc).__name__)
        return None
    if not usable_summary(summary):
        logger.warning("Document %s: the summary is empty or a refusal; documents.summary left as it is", ctx.document_id)
        return None
    return summary


def usable_summary(summary: str) -> bool:
    """False for an empty answer, or a short one (under MIN_SUMMARY_CHARS) that says the model
    found nothing to summarise."""
    text = summary.strip()
    said = text.lower().replace("’", "'")  # a curly apostrophe reads the same
    return bool(text) and not (len(text) < MIN_SUMMARY_CHARS and any(phrase in said for phrase in REFUSALS))


def extract_partner_chunks(
    path: Path,
    filename: str,
    file_type: str,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    max_vision_calls: int | None = None,
    max_ocr_pages: int | None = None,
) -> PartnerExtractionResult:
    """Extract, then transcribe scanned pages and summarise figures (largest first) in one vision
    pool, and cut flat chunks. The caps default to MAX_VISION_CALLS_PER_INGEST and
    MAX_OCR_PAGES_PER_INGEST."""
    extraction = EXTRACT[file_type](path, filename, settings)
    warnings = list(extraction.warnings)
    ocr_cap = settings.max_ocr_pages_per_ingest if max_ocr_pages is None else max_ocr_pages
    vision_cap = settings.max_vision_calls_per_ingest if max_vision_calls is None else max_vision_calls
    ocr_texts, ocr_counts, described = enrich(
        extraction, path, file_type, settings=settings, ai=ai, ctx=ctx, ocr_cap=ocr_cap, vision_cap=vision_cap, warnings=warnings
    )
    chunks = flat_chunks(filename, [*extraction.texts, *ocr_texts], extraction.tables, extraction.figures, described)
    if file_type == "csv" and len(chunks) > settings.max_csv_chunks:  # rows were already capped while read
        chunks = chunks[: settings.max_csv_chunks]
        warnings.append(f"Only the first {settings.max_csv_chunks:,} chunks of {filename} were indexed (MAX_CSV_CHUNKS).")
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
    seen: set[str] = set()
    unique = []
    for piece in pieces:
        if piece[3] not in seen:
            seen.add(piece[3])
            unique.append(piece)
    return [PartnerChunk(number, data, kind, unit, locator) for number, (unit, kind, locator, data) in enumerate(unique)]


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
    header row and the separator. A records table repeats the title line only: each of its rows is
    one `Column: value; ...` line that names its own columns."""
    title = f"Table ({chunking.locator_label(table.locator)}): {' '.join(table.lead_in.split())}".rstrip()
    if table.records:
        head, rows = title, [chunking._record(table.header, row) for row in table.rows]
    else:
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
