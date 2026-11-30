"""Ingest jobs (PLAN.md §3.8 B), figure summaries (§5.4), scanned-page OCR and startup recovery
(§3.8 F).

A job writes its version under ingest_id = job_id; one single-document update of
sources.active_ingest_id makes it live. On failure only that ingest_id is deleted, so the
previous version stays queryable. The source keeps its lock until the other versions are gone,
so no newer job can write rows that this job's cleanup would delete.

summarize_figures and transcribe_pages take any figure_summaries cache, or none, so the partner
plugin (app/rag/partner_pipeline.py) runs the same paid steps without sources or parents.
"""

import base64
import hashlib
import logging
import uuid
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from app.config import Settings, config_fingerprint
from app.errors import AppError
from app.extractors import EXTRACT, RENDER
from app.extractors.base import ExtractedText, Extraction, FigureCandidate, OcrPageCandidate, prepare_for_vision
from app.extractors.figures import Skip
from app.extractors.pdf import render_ocr_page
from app.rag import chunking
from app.rag.openai_client import EMBED_BATCH, OCR_PROMPT_SHA, PROMPT_SHA, AIClient
from app.rag.usage import UsageContext
from app.storage import document_reader
from app.storage.mongo_store import Doc, MongoStore, utcnow

logger = logging.getLogger(__name__)

MAX_LISTED = 50  # figure_skips.samples and warnings (§3.0)
OUTCOMES = ("summarized", "cached", "pending", "failed")  # per figure, reported in counts.figures
OCR_OUTCOMES = ("transcribed", "cached", "skipped_cap", "failed")  # per scanned page, in counts.ocr
INTERRUPTED = {"type": "Interrupted", "message": "The service restarted while this job was running."}

Described = tuple[str, str, str]  # one figure's (summary_key, summary, outcome)
ItemT = TypeVar("ItemT")


def summary_key(image_hash: str, model: str) -> str:
    """The figure_summaries key (§3.4): the pixels, the model and the prompt. The caption is
    formatted into the prompt but kept out of the key, so identical pixels reuse one description.

    ponytail: a raster's hash is PyMuPDF's digest of its base pixels, which leaves out the soft
    mask, so two same-sized flat-ink figures shaped only by their masks would share a summary.
    Fold the mask's digest into the key if such a pair ever turns up.
    """
    return hashlib.sha256(f"{image_hash}|{model}|{PROMPT_SHA}".encode()).hexdigest()


def ocr_key(image_hash: str, model: str) -> str:
    """The figure_summaries key of a page transcription: the rendered page, the model and the OCR prompt."""
    return hashlib.sha256(f"{image_hash}|{model}|{OCR_PROMPT_SHA}".encode()).hexdigest()


class JobRunner:
    """Submits, runs and recovers ingest jobs; the lifespan creates one per app."""

    def __init__(self, settings: Settings, store: MongoStore, ai: AIClient, executor: Executor) -> None:
        self.settings = settings
        self.store = store
        self.ai = ai
        self.executor = executor

    def submit(self, job_id: str) -> None:
        self.executor.submit(self.run_job, job_id)

    def run_job(self, job_id: str) -> None:
        """§3.8 B. Never raises: the job row records the outcome, and anything unexpected (MongoDB
        lost mid-rollback, say) is logged and left to the next startup's recovery."""
        try:
            self._run(job_id)
        except Exception:
            logger.exception("Ingest job %s stopped unexpectedly", job_id)

    def recover(self) -> None:
        """§3.8 F, run by the lifespan before serving. Assumes this is the only API process."""
        store = self.store
        for job in store.find_jobs("running"):
            source = store.get_source(job["source_id"])
            if source is not None and source.get("active_ingest_id") == job["_id"]:
                logger.warning("Finishing job %s, interrupted after its flip", job["_id"])
                self._finish(job, source["counts"])
            else:
                logger.warning("Rolling back job %s, interrupted before its flip", job["_id"])
                self._roll_back(job, INTERRUPTED)
        for source in store.find_sources("deleting"):
            logger.warning("Finishing the interrupted delete of source %s", source["_id"])
            store.purge_source_rows(source["_id"])
            document_reader.remove_source_files(self.settings.upload_dir, source["_id"])
            store.finish_delete(source["_id"])
        for job in store.find_jobs("queued"):
            self.submit(job["_id"])

    def _run(self, job_id: str) -> None:
        store = self.store
        job = store.claim_job(job_id)
        if job is None:
            return  # cancelled by DELETE, or claimed already
        if not store.start_processing(job["source_id"], job_id):
            store.finish_job(job_id, "cancelled")  # a DELETE took the source first
            return
        try:
            counts = self._ingest(job)
        except Exception as exc:
            logger.warning("Ingest job %s failed (%s); rolling back", job_id, type(exc).__name__, exc_info=True)
            self._roll_back(job, _error(exc))
            return
        self._finish(job, counts)

    def _ingest(self, job: Doc) -> Doc:
        """B3-B5: extract, transcribe scanned pages, summarise figures, chunk, write the new
        version and flip to it."""
        settings, store = self.settings, self.store
        job_id, file = job["_id"], job["file"]
        ctx = UsageContext(
            project_id=job["project_id"],
            source_id=job["source_id"],
            request_id=job.get("request_id"),
            job_id=job_id,
            client_tag=job["client_tag"],
        )
        path = document_reader.fetch_to_path(file["storage_ref"], settings.upload_dir)

        store.set_stage(job_id, "extracting")
        extraction = EXTRACT[file["file_type"]](path, file["filename"], settings)

        store.set_stage(job_id, "summarizing")
        warnings = list(extraction.warnings)
        ocr_texts, ocr_counts = transcribe_pages(
            extraction.ocr_pages,
            path,
            settings=settings,
            ai=self.ai,
            ctx=ctx,
            cache=store,
            cap=settings.max_ocr_pages_per_ingest,
            warnings=warnings,
        )
        extraction.texts = sorted([*extraction.texts, *ocr_texts], key=lambda item: item.unit)
        described = summarize_figures(
            extraction.figures,
            path,
            file["file_type"],
            settings=settings,
            ai=self.ai,
            ctx=ctx,
            cache=store,
            cap=job["options"]["max_vision_calls"],
            warnings=warnings,
        )

        # Children are embedded and written one batch at a time (memory bounded by one batch);
        # parents follow. Nothing of this version is visible before the flip.
        store.set_stage(job_id, "embedding")
        parents, children = _parent_docs(job, extraction, described)
        for start in range(0, len(children), EMBED_BATCH):
            batch = children[start : start + EMBED_BATCH]
            vectors = self.ai.embed([text for _, text in batch], ctx=ctx)  # 1536 dims, checked by AIClient
            store.insert_chunks([_chunk(parent, text, vector) for (parent, text), vector in zip(batch, vectors, strict=True)])

        store.set_stage(job_id, "writing")
        store.insert_parents(parents)

        store.set_stage(job_id, "publishing")
        counts = _counts(extraction, parents, children, described, ocr_counts)
        live = {
            **file,
            "config_fingerprint": config_fingerprint(settings),
            "counts": counts,
            "figure_skips": figure_skips(extraction.skips),
            "warnings": warnings[:MAX_LISTED],
        }
        if not store.publish(job["source_id"], job_id, live):
            raise RuntimeError("The source lock was lost before the flip.")
        return counts

    def _finish(self, job: Doc, counts: Doc) -> None:
        """B6-B7 once the version is live: drop every other version and stored file, then release."""
        source_id, job_id = job["source_id"], job["_id"]
        self.store.delete_stale(source_id, job_id)
        document_reader.remove_other_files(self.settings.upload_dir, source_id, job["file"]["storage_ref"])
        self.store.release_source(source_id, job_id)
        self.store.finish_job(job_id, "succeeded", counts=counts)

    def _roll_back(self, job: Doc, error: Doc) -> None:
        """Drop only this job's rows and its upload (unless that file is the live version's); the
        lock is released last, so no new upload can reuse the file while it is being removed."""
        source_id, job_id, storage_ref = job["source_id"], job["_id"], job["file"]["storage_ref"]
        self.store.delete_version(source_id, job_id)
        source = self.store.get_source(source_id)
        if source is None or source.get("storage_ref") != storage_ref:
            document_reader.remove_file(storage_ref)
        self.store.fail_source(source_id, job_id, error)
        self.store.finish_job(job_id, "failed", error=error)


def summarize_figures(
    figures: list[FigureCandidate],
    path: Path,
    file_type: str,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    cache: Any,
    cap: int,
    warnings: list[str],
) -> list[Described]:
    """§5.4: cached summaries first (free, uncapped), then the largest uncached figures up to
    `cap`, VISION_CONCURRENCY at a time; the rest stay pending. A failed call marks its figure
    failed and adds a warning. Pending and failed figures are embedded by caption. `cache` is a
    figure_summaries store (cached_summaries, cache_summary) or None."""
    keys = [summary_key(figure.image_hash, settings.vision_model) for figure in figures]
    summaries = cache.cached_summaries(keys) if cache is not None else {}
    outcomes = dict.fromkeys(summaries, "cached")
    largest: dict[str, FigureCandidate] = {}  # one figure per uncached key, largest drawn area first
    for key, figure in sorted(zip(keys, figures), key=lambda pair: pair[1].area, reverse=True):
        if key not in outcomes:
            largest.setdefault(key, figure)
    todo = list(largest.items())[:cap]
    outcomes |= dict.fromkeys(list(largest)[len(todo) :], "pending")
    render = RENDER[file_type]

    def describe(figure: FigureCandidate) -> str:
        return ai.summarize_figure(_data_url(render(path, figure.figure_locator)), figure.caption, ctx=ctx)

    for (key, figure), result in zip(todo, _attempt(describe, todo, settings.vision_concurrency)):
        if isinstance(result, Exception):
            logger.warning("Figure %s of job %s not summarised", key[:12], ctx.job_id, exc_info=result)
            outcomes[key] = "failed"
            label = chunking.locator_label(figure.locator)
            warnings.append(
                f"A figure on {label} could not be summarised ({type(result).__name__}); it is indexed by its caption."
            )
            continue
        outcomes[key] = "summarized"
        summaries[key] = result
        if cache is not None:
            cache.cache_summary(
                key,
                {
                    "image_hash": figure.image_hash,
                    "model": settings.vision_model,
                    "prompt_sha": PROMPT_SHA,
                    "detail": settings.vision_detail,
                    "summary": result,
                    "job_id": ctx.job_id,
                    "created_at": utcnow(),
                },
            )
    return [(key, summaries.get(key, ""), outcomes[key]) for key in keys]


def transcribe_pages(
    pages: list[OcrPageCandidate],
    path: Path,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    cache: Any,
    cap: int,
    warnings: list[str],
) -> tuple[list[ExtractedText], Doc]:
    """OCR of scanned PDF pages, cached like figure summaries: cached transcriptions first (free,
    uncapped), then uncached pages in page order up to `cap`, VISION_CONCURRENCY at a time. Each
    transcription becomes a text unit located {"page": n, "ocr": True}; a page past the cap or
    whose call failed adds a warning and is not indexed. Returns the texts and counts.ocr."""
    keys = [ocr_key(page.image_hash, settings.ocr_model) for page in pages]
    texts = cache.cached_summaries(keys) if cache is not None else {}
    outcomes = dict.fromkeys(texts, "cached")
    distinct: dict[str, OcrPageCandidate] = {}  # one call per page image, in page order
    for key, page in zip(keys, pages):
        if key not in outcomes:
            distinct.setdefault(key, page)
    todo = list(distinct.items())[:cap]
    outcomes |= dict.fromkeys(list(distinct)[len(todo) :], "skipped_cap")

    def transcribe(page: OcrPageCandidate) -> str:
        return ai.ocr_page(_data_url(render_ocr_page(path, page.page)), ctx=ctx)

    for (key, page), result in zip(todo, _attempt(transcribe, todo, settings.vision_concurrency)):
        if isinstance(result, Exception):
            logger.warning("Page %s of job %s not transcribed", page.page, ctx.job_id, exc_info=result)
            outcomes[key] = "failed"
            warnings.append(
                f"Scanned page {page.page} could not be transcribed ({type(result).__name__}); it is not indexed."
            )
            continue
        outcomes[key] = "transcribed"
        texts[key] = result
        if cache is not None:
            cache.cache_summary(
                key,
                {
                    "kind": "ocr",
                    "image_hash": page.image_hash,
                    "model": settings.ocr_model,
                    "prompt_sha": OCR_PROMPT_SHA,
                    "detail": settings.vision_detail,
                    "summary": result,
                    "job_id": ctx.job_id,
                    "created_at": utcnow(),
                },
            )
    by_outcome = Counter(outcomes[key] for key in keys)
    if by_outcome["skipped_cap"]:
        warnings.append(
            f"{by_outcome['skipped_cap']} scanned page(s) were not transcribed: the OCR cap is {cap} pages per ingest."
        )
    extracted = [
        ExtractedText(page.unit, texts[key], page.locator | {"ocr": True})
        for key, page in zip(keys, pages)
        if key in texts
    ]
    return extracted, {"detected": len(pages), **{outcome: by_outcome[outcome] for outcome in OCR_OUTCOMES}}


def figure_counts(extraction: Extraction, described: list[Described]) -> Doc:
    """counts.figures (§3.3): candidates, skipped and one count per OUTCOMES entry."""
    outcomes = Counter(outcome for _, _, outcome in described)
    return {
        "candidates": len(extraction.figures) + len(extraction.skips),
        "skipped": len(extraction.skips),
        **{outcome: outcomes[outcome] for outcome in OUTCOMES},
    }


def figure_skips(skips: list[Skip]) -> Doc:
    """sources.figure_skips: counts by reason plus the first samples; nothing is dropped silently."""
    return {
        "by_reason": dict(Counter(skip.reason for skip in skips)),
        "samples": [
            {"unit": skip.page, "kind": skip.kind, "reason": skip.reason, "bbox": list(skip.bbox)}
            for skip in skips[:MAX_LISTED]
        ],
    }


def _data_url(image: bytes) -> str:
    """Image bytes as the data: URL a vision call sends, normalised by prepare_for_vision."""
    data, mime = prepare_for_vision(image)
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _attempt(call: Callable[[ItemT], str], todo: list[tuple[str, ItemT]], concurrency: int) -> list[str | Exception]:
    """`call` on every (key, item), `concurrency` at a time, results in order. Best effort: a
    failure comes back as its exception, so one bad image never fails the document."""

    def run(entry: tuple[str, ItemT]) -> str | Exception:
        try:
            return call(entry[1])
        except Exception as exc:
            return exc

    with ThreadPoolExecutor(concurrency, thread_name_prefix="vision") as pool:
        return list(pool.map(run, todo))


def _parent_docs(job: Doc, extraction: Extraction, described: list[Described]) -> tuple[list[Doc], list[tuple[Doc, str]]]:
    """Parent rows (§3.2) under ingest_id = job_id, and every child text paired with its parent."""
    file = job["file"]
    filename = file["filename"]
    common = {
        "source_id": job["source_id"],
        "project_id": job["project_id"],
        "ingest_id": job["_id"],
        "filename": filename,
        "file_type": file["file_type"],
        "storage_ref": file["storage_ref"],
        "file_hash": file["file_hash"],
        "created_at": utcnow(),
    }
    built = [(parent, {}) for item in extraction.texts for parent in chunking.text_parents(filename, item)]
    built += [(parent, {}) for table in extraction.tables for parent in chunking.table_parents(filename, table)]
    for figure, (key, summary, outcome) in zip(extraction.figures, described, strict=True):
        figure_fields = {
            "figure_locator": figure.figure_locator,
            "image_hash": figure.image_hash,
            "summary_key": key,
            "vision_status": "done" if outcome in ("summarized", "cached") else outcome,
            "caption": figure.caption,
            "area": figure.area,
        }
        built.append((chunking.figure_parent(filename, figure, summary), figure_fields))
    parents, children = [], []
    for parent, extra in built:
        doc = {
            "_id": uuid.uuid4().hex,
            **common,
            "content_type": parent.content_type,
            "text": parent.text,
            "locator": parent.locator,
            **extra,
        }
        parents.append(doc)
        children += [(doc, text) for text in parent.children]
    return parents, children


def _chunk(parent: Doc, text: str, embedding: list[float]) -> Doc:
    """A chunk row (§3.1): its parent's ids and locator, the embedded text and the vector."""
    inherited = ("source_id", "project_id", "ingest_id", "content_type", "locator")
    return {"parent_id": parent["_id"], **{name: parent[name] for name in inherited}, "text": text, "embedding": embedding}


def _counts(
    extraction: Extraction, parents: list[Doc], children: list[tuple[Doc, str]], described: list[Described], ocr: Doc
) -> Doc:
    """sources.counts and jobs.counts (§3.3)."""
    by_type = Counter(parent["content_type"] for parent, _ in children)
    return {
        "units": extraction.units,
        "parents": len(parents),
        "chunks": len(children),
        "by_type": {kind: by_type[kind] for kind in ("text", "table", "figure")},
        "figures": figure_counts(extraction, described),
        "ocr": ocr,
    }


def _error(exc: Exception) -> Doc:
    """jobs.error and sources.last_error: never a secret or document text (§3.5)."""
    message = exc.detail if isinstance(exc, AppError) else "Ingestion failed; see the server log."
    return {"type": type(exc).__name__, "message": message[:500]}
