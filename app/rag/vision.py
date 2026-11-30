"""The paid enrichment steps of an ingest: figure summaries (PLAN.md §5.4) and scanned-page OCR,
both cached in figure_summaries.

summarize_figures and transcribe_pages take any figure_summaries cache (cached_summaries,
cache_summary), or None, and never raise for one bad image: a failed call is counted, warned
about and left out, so one figure never fails the document.
"""

import base64
import hashlib
import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from app.config import Settings
from app.extractors import RENDER
from app.extractors.base import ExtractedText, Extraction, FigureCandidate, OcrPageCandidate, prepare_for_vision
from app.extractors.figures import Skip
from app.extractors.pdf import render_ocr_page
from app.rag import chunking
from app.rag.openai_client import OCR_PROMPT_SHA, PROMPT_SHA, AIClient
from app.rag.usage import UsageContext
from app.storage.mongo_store import Doc, utcnow

logger = logging.getLogger(__name__)

MAX_LISTED = 50  # figure_skips.samples
OUTCOMES = ("summarized", "cached", "pending", "failed")  # per figure, reported in counts.figures
OCR_OUTCOMES = ("transcribed", "cached", "skipped_cap", "failed")  # per scanned page, in counts.ocr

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
    failed and adds a warning. Pending and failed figures are embedded by caption."""
    keys = [summary_key(figure.image_hash, settings.vision_model) for figure in figures]
    summaries = cache.cached_summaries(keys) if cache is not None else {}
    outcomes = dict.fromkeys(summaries, "cached")
    largest: dict[str, FigureCandidate] = {}  # one figure per uncached key, largest area first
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
            logger.warning("Figure %s of document %s not summarised", key[:12], ctx.source_id, exc_info=result)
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
                    "document_id": ctx.source_id,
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
            logger.warning("Page %s of document %s not transcribed", page.page, ctx.source_id, exc_info=result)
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
                    "document_id": ctx.source_id,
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
    """Skipped figure candidates: counts by reason plus the first samples; nothing is dropped silently."""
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
