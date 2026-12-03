"""Scanned-page OCR: per-page detection in the PDF extractor, AIClient.ocr_page, and OCR inside an
extraction (one render per page, cap, failure, rate limit). Offline: FakeOpenAI answers every call."""

import io

import openai
import pymupdf
import pytest
from PIL import Image
from pydantic import ValidationError

from app.errors import RateLimitExceededError
from app.extractors import figures, pdf
from app.rag import partner_pipeline as pp
from app.rag.openai_client import OCR_PROMPT, AIClient
from app.rag.usage import UsageContext
from factories import DOC_ID, PROSE, checker_pixmap, hybrid_pdf_bytes, make_settings, prose_page, scan_page
from fake_openai import FakeOpenAI, status_error, text_response

HYBRID = hybrid_pdf_bytes()
TRANSCRIPT = "# Scanned page\n\n| Item | Qty |\n|---|---|\n| Bolt | 3 |"
NO_OCR = {"detected": 0, "transcribed": 0, "skipped_cap": 0, "failed": 0}


def outlined(document, paths=25):
    """Text drawn as outlines: no text layer, many small filled paths."""
    page = document.new_page()
    for i in range(paths):
        page.draw_rect(pymupdf.Rect(72 + 12 * i, 100, 80 + 12 * i, 112), color=(0, 0, 0), fill=(0, 0, 0))


def small_figure(document):
    document.new_page().insert_image(pymupdf.Rect(72, 72, 272, 272), pixmap=checker_pixmap())


def ruled_prose_page(document):
    """Native text under one drawn rule: a digital page the table and vector passes still read."""
    prose_page(document)
    document[-1].draw_line((72, 400), (523, 400))


def build(*pages):
    with pymupdf.open() as document:
        for add in pages:
            add(document)
        return document.tobytes()


def extract(tmp_path, content):
    path = tmp_path / "doc.pdf"
    path.write_bytes(content)
    return pdf.extract(path, "doc.pdf", make_settings(tmp_path / "uploads")), path


# --- detection ---


@pytest.mark.parametrize(
    ("add", "transcribed"),
    [
        (scan_page, True),
        (lambda document: scan_page(document, footer="Page 3 of 9"), True),
        (outlined, True),
        (lambda document: document.new_page(), False),
        (lambda document: outlined(document, paths=19), False),
        (small_figure, False),
        (prose_page, False),
        (lambda document: scan_page(document, footer=PROSE), False),
    ],
    ids=[
        "scanned-raster",
        "scan-with-short-footer",
        "outlined-text",
        "blank",
        "too-few-drawings",
        "small-figure",
        "native-text",
        "searchable-scan",
    ],
)
def test_only_a_page_without_a_text_layer_that_is_not_blank_goes_to_ocr(tmp_path, add, transcribed):
    extraction, _ = extract(tmp_path, build(add))
    assert bool(extraction.ocr_pages) is transcribed
    if transcribed:  # a scan is transcribed, never indexed as a figure or a table
        assert (extraction.texts, extraction.tables, extraction.figures, extraction.skips) == ([], [], [], [])


def test_a_hybrid_pdf_lists_only_its_scanned_pages_without_rendering_them(tmp_path, monkeypatch):
    rendered = []
    monkeypatch.setattr(pdf, "_ocr_png", lambda page: rendered.append(page.number) or b"")
    content = build(prose_page, scan_page, lambda document: scan_page(document, footer="Page 3 of 9"), outlined)
    extraction, _ = extract(tmp_path, content)
    assert [text.unit for text in extraction.texts] == [1]
    assert [(page.unit, page.page, page.locator) for page in extraction.ocr_pages] == [
        (2, 2, {"page": 2}),
        (3, 3, {"page": 3}),
        (4, 4, {"page": 4}),
    ]
    assert rendered == []  # rendered once, later, for its OCR call only


def test_scanned_pages_skip_table_and_figure_detection(tmp_path, monkeypatch):
    seen = []

    def spy(name, original):
        def wrapper(page, *args, **kwargs):
            seen.append((name, page.number + 1))
            return original(page, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(figures, "raster_figures", spy("raster", figures.raster_figures))
    monkeypatch.setattr(figures, "vector_figures", spy("vector", figures.vector_figures))
    monkeypatch.setattr(pymupdf.Page, "find_tables", spy("tables", pymupdf.Page.find_tables))
    monkeypatch.setattr(pymupdf.Page, "get_layout", spy("onnx-layout", pymupdf.Page.get_layout))
    extract(tmp_path, build(scan_page, ruled_prose_page, outlined))
    assert seen == [("tables", 2), ("raster", 2), ("vector", 2)]  # the digital page never loads ONNX


@pytest.mark.parametrize(
    ("width", "height", "pixels"),
    [(612, 792, (1530, 1980)), (14400, 7200, (2048, 1024))],
    ids=["letter-at-180-dpi", "poster-capped-at-vision-edge"],
)
def test_pages_render_at_ocr_dpi_within_the_vision_edge(tmp_path, width, height, pixels):
    def page(document):
        new = document.new_page(width=width, height=height)
        new.insert_image(new.rect, pixmap=checker_pixmap())

    _, path = extract(tmp_path, build(page))
    with Image.open(io.BytesIO(pdf.render_ocr_page(path, 1))) as image:
        assert (image.format, image.size) == ("PNG", pixels)


# --- AIClient.ocr_page and settings ---


@pytest.mark.parametrize(("effort", "reasoning"), [(None, {}), ("low", {"reasoning": {"effort": "low"}})], ids=["no-effort", "effort"])
def test_ocr_page_request_shape_and_ledger_row(tmp_path, effort, reasoning):
    settings = make_settings(tmp_path / "uploads", vision_reasoning_effort=effort)
    fake = FakeOpenAI(text_response(f"  {TRANSCRIPT}  "))
    ctx = UsageContext(job_id="job-1")

    assert AIClient(settings, fake).ocr_page("data:image/png;base64,AAAA", ctx=ctx) == TRANSCRIPT

    content = [
        {"type": "input_text", "text": OCR_PROMPT},
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high"},
    ]
    assert fake.calls == [
        (
            "responses.create",
            {
                "model": "gpt-6.1-terra",
                "input": [{"role": "user", "content": content}],
                "store": False,
                "max_output_tokens": 4000,
                **reasoning,
            },
        )
    ]
    [row] = ctx.records
    assert (row["operation"], row["model"], row["status"], row["job_id"], row["items"]) == ("ocr", "gpt-6.1-terra", "success", "job-1", 1)
    assert row["estimated_cost_usd"] > 0


def test_ocr_model_falls_back_to_the_vision_model_and_must_be_priced(tmp_path):
    assert make_settings(tmp_path).ocr_model == "gpt-6.1-terra"
    assert make_settings(tmp_path, vision_model="gpt-6-luna").ocr_model == "gpt-6-luna"
    luna = make_settings(tmp_path, ocr_model="gpt-6-luna")
    fake = FakeOpenAI(text_response("Words."))
    ctx = UsageContext()
    AIClient(luna, fake).ocr_page("data:image/png;base64,AAAA", ctx=ctx)
    assert fake.calls[0][1]["model"] == ctx.records[0]["model"] == "gpt-6-luna"
    with pytest.raises(ValidationError, match="no price for model"):
        make_settings(tmp_path, ocr_model="gpt-unpriced")


# --- inside an extraction ---


def run(tmp_path, content, fake, **overrides):
    path = tmp_path / "scan.pdf"
    path.write_bytes(content)
    settings = make_settings(tmp_path / "uploads", **overrides)
    ctx = UsageContext(tenant_id="TAMARA", document_id=DOC_ID)
    return pp.extract_partner_chunks(path, "scan.pdf", "pdf", settings=settings, ai=AIClient(settings, fake), ctx=ctx), ctx


def ocr_calls(fake):
    return [kwargs for endpoint, kwargs in fake.calls if endpoint == "responses.create"]


def test_a_scanned_page_is_transcribed_and_indexed_as_text(tmp_path):
    fake = FakeOpenAI(text_response(TRANSCRIPT))
    result, ctx = run(tmp_path, HYBRID, fake)
    assert result.counts["ocr"] == {**NO_OCR, "detected": 1, "transcribed": 1}
    assert result.counts["by_type"] == {"text": 2, "table": 0, "figure": 0}
    [call] = ocr_calls(fake)
    assert call["input"][0]["content"][0]["text"] == OCR_PROMPT
    assert call["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
    assert result.chunks[1].chunk_data == f"scan.pdf | page 2\n{TRANSCRIPT}"
    [row] = ctx.records
    assert (row["operation"], row["tenantId"], row["documentId"]) == ("ocr", "TAMARA", DOC_ID)


def test_the_ocr_cap_transcribes_pages_in_order_and_warns(tmp_path):
    fake = FakeOpenAI(text_response("Pattern twenty."))
    content = build(scan_page, lambda document: scan_page(document, square=10), scan_page)
    result, _ = run(tmp_path, content, fake, max_ocr_pages_per_ingest=1)
    assert result.counts["ocr"] == {**NO_OCR, "detected": 3, "transcribed": 1, "skipped_cap": 2}
    assert len(ocr_calls(fake)) == 1
    assert [chunk.chunk_data.split("\n")[0] for chunk in result.chunks] == ["scan.pdf | page 1"]
    assert result.warnings == ["2 scanned page(s) were not transcribed: the OCR cap is 1 pages per ingest."]


def test_a_failed_transcription_warns_and_the_extraction_still_succeeds(tmp_path):
    fake = FakeOpenAI(status_error(openai.InternalServerError, 500, "Server error."))
    result, ctx = run(tmp_path, HYBRID, fake)
    assert result.counts["ocr"] == {**NO_OCR, "detected": 1, "failed": 1}
    assert result.warnings == ["Scanned page 2 could not be transcribed (UpstreamUnavailableError); it is not indexed."]
    assert [chunk.chunk_data.split("\n")[0] for chunk in result.chunks] == ["scan.pdf | page 1"]
    assert [row["status"] for row in ctx.records] == ["error"]


def test_a_rate_limited_transcription_fails_the_extraction_for_a_later_retry(tmp_path):
    fake = FakeOpenAI(status_error(openai.RateLimitError, 429))
    with pytest.raises(RateLimitExceededError):
        run(tmp_path, HYBRID, fake)
