"""The paid enrichment steps of an ingest: scanned-page OCR and figure summaries.

enrich never raises for one bad image: a failed call is counted, warned about and left out, so one
figure never fails the document. A rate limit is the exception (RateLimitExceededError): it fails
the job for BullMQ to retry later, instead of indexing every remaining figure by its caption alone.
"""

import base64
import logging
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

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
Call = Callable[[UsageContext], str]  # one vision call; its api_usage rows go to the context it gets

# One image is rendered and normalised at a time: full-size pixels never pile up in a 512 MiB pod,
# and a quarter of a CPU gains nothing from more. Only the HTTP waits overlap.
_PIXELS = threading.Lock()


def enrich(
    extraction: Extraction,
    path: Path,
    file_type: str,
    *,
    settings: Settings,
    ai: AIClient,
    ctx: UsageContext,
    ocr_cap: int,
    vision_cap: int,
    warnings: list[str],
) -> tuple[list[ExtractedText], dict[str, int], list[Described]]:
    """Every vision call of the document in one pool, VISION_CONCURRENCY at a time: the scanned
    pages in page order, up to `ocr_cap`, then the largest distinct figures, up to `vision_cap`
    (identical pixels are described once). Results are merged back by position, never by
    completion order. Returns the OCR texts (located {"page": n, "ocr": True}), counts.ocr and
    one Described per figure; pending and failed figures are embedded by caption."""
    pages = extraction.ocr_pages[:ocr_cap]
    largest: dict[str, FigureCandidate] = {}  # one figure per distinct image, largest area first
    for figure in sorted(extraction.figures, key=lambda figure: figure.area, reverse=True):
        largest.setdefault(figure.image_hash, figure)
    todo = list(largest.items())[:vision_cap]
    calls: list[Call] = [partial(_transcribe, ai, path, page) for page in pages]
    calls += [partial(_describe, ai, RENDER[file_type], path, figure) for _, figure in todo]  # no figure, no renderer
    results = _attempt(calls, settings.vision_concurrency, ctx)

    texts: list[ExtractedText] = []
    for page, result in zip(pages, results):
        if isinstance(result, Exception):
            logger.warning("Page %s of document %s not transcribed", page.page, ctx.document_id, exc_info=result)
            warnings.append(f"Scanned page {page.page} could not be transcribed ({type(result).__name__}); it is not indexed.")
            continue
        texts.append(ExtractedText(page.unit, result, page.locator | {"ocr": True}))
    past_cap = len(extraction.ocr_pages) - len(pages)
    if past_cap:
        warnings.append(f"{past_cap} scanned page(s) were not transcribed: the OCR cap is {ocr_cap} pages per ingest.")
    counts = {"detected": len(extraction.ocr_pages), "transcribed": len(texts), "skipped_cap": past_cap, "failed": len(pages) - len(texts)}

    outcomes = dict.fromkeys(list(largest)[len(todo) :], "pending")
    summaries: dict[str, str] = {}
    for (key, figure), result in zip(todo, results[len(pages) :]):
        if isinstance(result, Exception):
            logger.warning("Figure %s of document %s not summarised", key[:12], ctx.document_id, exc_info=result)
            outcomes[key] = "failed"
            label = chunking.locator_label(figure.locator)
            warnings.append(f"A figure on {label} could not be summarised ({type(result).__name__}); it is indexed by its caption.")
            continue
        outcomes[key] = "summarized"
        summaries[key] = result
    described = [(figure.image_hash, summaries.get(figure.image_hash, ""), outcomes[figure.image_hash]) for figure in extraction.figures]
    return texts, counts, described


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


def _transcribe(ai: AIClient, path: Path, page: OcrPageCandidate, ctx: UsageContext) -> str:
    """OCR of one scanned page, rendered for this call only."""
    with _PIXELS:
        image = _data_url(render_ocr_page(path, page.page))
    return ai.ocr_page(image, ctx=ctx)


def _describe(ai: AIClient, render: Callable[[Path, dict], bytes], path: Path, figure: FigureCandidate, ctx: UsageContext) -> str:
    """A summary of one figure, rendered for this call only."""
    with _PIXELS:
        image = _data_url(render(path, figure.figure_locator))
    return ai.summarize_figure(image, figure.caption, ctx=ctx)


def _data_url(image: bytes) -> str:
    """Image bytes as the data: URL a vision call sends, normalised by prepare_for_vision."""
    data, mime = prepare_for_vision(image)
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _attempt(calls: list[Call], concurrency: int, ctx: UsageContext) -> list[str | Exception]:
    """Every call, `concurrency` at a time, results in call order. Best effort: a failure comes
    back as its exception, so one bad image never fails the document. A rate limit is raised
    instead once the running calls end; the calls not yet started are cancelled. Each call buffers
    its api_usage rows in a context of its own, merged into ctx.records in call order afterwards,
    failures included: no pool thread ever writes a shared list."""
    own = [replace(ctx, records=[]) for _ in calls]

    def run(call: Call, call_ctx: UsageContext) -> str | Exception:
        try:
            return call(call_ctx)
        except RateLimitExceededError:
            raise
        except Exception as exc:
            return exc

    try:
        with ThreadPoolExecutor(concurrency, thread_name_prefix="vision") as pool:
            return list(pool.map(run, calls, own))
    finally:
        for call_ctx in own:
            ctx.records.extend(call_ctx.records)
