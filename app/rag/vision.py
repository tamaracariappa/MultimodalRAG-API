"""The paid enrichment steps of an ingest: figure summaries and scanned-page OCR.

summarize_figures and transcribe_pages never raise for one bad image: a failed call is counted,
warned about and left out, so one figure never fails the document. A rate limit is the exception
(RateLimitExceededError): it fails the job for BullMQ to retry later, instead of indexing every
remaining figure by its caption alone.
"""

import base64
import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from app.config import Settings
from app.errors import RateLimitExceededError
from app.extractors import RENDER
from app.extractors.base import ExtractedText, Extraction, FigureCandidate, OcrPageCandidate, prepare_for_vision
from app.extractors.figures import Skip
from app.extractors.pdf import render_ocr_page
from app.rag import chunking
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext

logger = logging.getLogger(__name__)

MAX_LISTED = 50  # figure_skips.samples
OUTCOMES = ("summarized", "pending", "failed")  # per figure, reported in counts.figures

Described = tuple[str, str, str]  # one figure's (image_hash, summary, outcome)
ItemT = TypeVar("ItemT")


def summarize_figures(
    figures: list[FigureCandidate],
    path: Path,
    file_type: str,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    cap: int,
    warnings: list[str],
) -> list[Described]:
    """The largest distinct figures first, up to `cap`, VISION_CONCURRENCY at a time; the rest
    stay pending. Identical pixels are described once. A failed call marks its figure failed and
    adds a warning. Pending and failed figures are embedded by caption."""
    keys = [figure.image_hash for figure in figures]
    largest: dict[str, FigureCandidate] = {}  # one figure per distinct image, largest area first
    for key, figure in sorted(zip(keys, figures), key=lambda pair: pair[1].area, reverse=True):
        largest.setdefault(key, figure)
    todo = list(largest.items())[:cap]
    outcomes = dict.fromkeys(list(largest)[len(todo) :], "pending")
    summaries: dict[str, str] = {}
    render = RENDER[file_type]

    def describe(figure: FigureCandidate) -> str:
        return ai.summarize_figure(_data_url(render(path, figure.figure_locator)), figure.caption, ctx=ctx)

    results = _attempt(describe, [figure for _, figure in todo], settings.vision_concurrency)
    for (key, figure), result in zip(todo, results):
        if isinstance(result, Exception):
            logger.warning("Figure %s of document %s not summarised", key[:12], ctx.document_id, exc_info=result)
            outcomes[key] = "failed"
            label = chunking.locator_label(figure.locator)
            warnings.append(
                f"A figure on {label} could not be summarised ({type(result).__name__}); it is indexed by its caption."
            )
            continue
        outcomes[key] = "summarized"
        summaries[key] = result
    return [(key, summaries.get(key, ""), outcomes[key]) for key in keys]


def transcribe_pages(
    pages: list[OcrPageCandidate],
    path: Path,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    cap: int,
    warnings: list[str],
) -> tuple[list[ExtractedText], dict[str, int]]:
    """OCR of scanned PDF pages in page order, up to `cap`, VISION_CONCURRENCY at a time; each page
    is rendered once, for its call. A transcription becomes a text unit located
    {"page": n, "ocr": True}; a page past the cap or whose call failed adds a warning and is not
    indexed. Returns the texts and counts.ocr."""
    todo = pages[:cap]

    def transcribe(page: OcrPageCandidate) -> str:
        return ai.ocr_page(_data_url(render_ocr_page(path, page.page)), ctx=ctx)

    texts: list[ExtractedText] = []
    for page, result in zip(todo, _attempt(transcribe, todo, settings.vision_concurrency)):
        if isinstance(result, Exception):
            logger.warning("Page %s of document %s not transcribed", page.page, ctx.document_id, exc_info=result)
            warnings.append(
                f"Scanned page {page.page} could not be transcribed ({type(result).__name__}); it is not indexed."
            )
            continue
        texts.append(ExtractedText(page.unit, result, page.locator | {"ocr": True}))
    past_cap = len(pages) - len(todo)
    if past_cap:
        warnings.append(f"{past_cap} scanned page(s) were not transcribed: the OCR cap is {cap} pages per ingest.")
    counts = {"detected": len(pages), "transcribed": len(texts), "skipped_cap": past_cap, "failed": len(todo) - len(texts)}
    return texts, counts


def figure_counts(extraction: Extraction, described: list[Described]) -> dict[str, int]:
    """counts.figures: candidates, skipped and one count per OUTCOMES entry."""
    outcomes = Counter(outcome for _, _, outcome in described)
    return {
        "candidates": len(extraction.figures) + len(extraction.skips),
        "skipped": len(extraction.skips),
        **{outcome: outcomes[outcome] for outcome in OUTCOMES},
    }


def figure_skips(skips: list[Skip]) -> dict[str, Any]:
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


def _attempt(call: Callable[[ItemT], str], items: list[ItemT], concurrency: int) -> list[str | Exception]:
    """`call` on every item, `concurrency` at a time, results in order. Best effort: a failure
    comes back as its exception, so one bad image never fails the document. A rate limit is
    raised instead; the calls not yet started are cancelled."""

    def run(item: ItemT) -> str | Exception:
        try:
            return call(item)
        except RateLimitExceededError:
            raise
        except Exception as exc:
            return exc

    with ThreadPoolExecutor(concurrency, thread_name_prefix="vision") as pool:
        return list(pool.map(run, items))
