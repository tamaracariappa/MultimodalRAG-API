"""Scanned-page OCR: per-page detection in the PDF extractor, AIClient.ocr_page, and OCR inside
ingest jobs (cache, cap, failure). Offline: FakeOpenAI answers every call."""

import hashlib
import io

import openai
import pymupdf
import pytest
from PIL import Image
from pydantic import ValidationError

from app.config import config_fingerprint
from app.extractors import figures, pdf
from app.rag import ingest as ingest_module
from app.rag.openai_client import OCR_PROMPT, OCR_PROMPT_SHA, AIClient
from app.rag.usage import UsageContext
from app.storage.mongo_store import MongoStore
from factories import (
    INGEST_HEADERS,
    PROSE,
    checker_pixmap,
    hybrid_pdf_bytes,
    make_settings,
    prose_page,
    scan_page,
)
from fake_openai import FakeOpenAI, embed_inputs, status_error, text_response

HYBRID = hybrid_pdf_bytes()
TRANSCRIPT = "# Scanned page\n\n| Item | Qty |\n|---|---|\n| Bolt | 3 |"
NO_OCR = {"detected": 0, "transcribed": 0, "cached": 0, "skipped_cap": 0, "failed": 0}


def outlined(document, paths=25):
    """Text drawn as outlines: no text layer, many small filled paths."""
    page = document.new_page()
    for i in range(paths):
        page.draw_rect(pymupdf.Rect(72 + 12 * i, 100, 80 + 12 * i, 112), color=(0, 0, 0), fill=(0, 0, 0))


def small_figure(document):
    document.new_page().insert_image(pymupdf.Rect(72, 72, 272, 272), pixmap=checker_pixmap())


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


def test_a_hybrid_pdf_transcribes_only_its_scanned_pages_with_stable_hashes(tmp_path):
    content = build(prose_page, scan_page, lambda document: scan_page(document, footer="Page 3 of 9"), outlined)
    extraction, path = extract(tmp_path, content)
    assert [text.unit for text in extraction.texts] == [1]
    assert [(page.unit, page.page, page.locator) for page in extraction.ocr_pages] == [
        (2, 2, {"page": 2}),
        (3, 3, {"page": 3}),
        (4, 4, {"page": 4}),
    ]
    for page in extraction.ocr_pages:  # the on-demand render is exactly what was hashed
        assert hashlib.sha256(pdf.render_ocr_page(path, page.page)).hexdigest() == page.image_hash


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
    extract(tmp_path, build(scan_page, prose_page, outlined))
    assert seen == [("tables", 2), ("raster", 2), ("vector", 2)]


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
def test_ocr_page_request_shape_and_ledger_row(tmp_path, db, effort, reasoning):
    settings = make_settings(tmp_path / "uploads", vision_reasoning_effort=effort, usage_fallback_path=tmp_path / "usage.jsonl")
    fake = FakeOpenAI(text_response(f"  {TRANSCRIPT}  "))
    ai = AIClient(settings, MongoStore(db), fake)

    assert ai.ocr_page("data:image/png;base64,AAAA", ctx=UsageContext(job_id="job-1")) == TRANSCRIPT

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
    [row] = db.api_usage.find()
    assert (row["operation"], row["model"], row["status"], row["job_id"], row["items"]) == (
        "ocr",
        "gpt-6.1-terra",
        "success",
        "job-1",
        1,
    )
    assert row["estimated_cost_usd"] > 0


def test_ocr_model_falls_back_to_the_vision_model_and_must_be_priced(tmp_path, db):
    assert make_settings(tmp_path).ocr_model == "gpt-6.1-terra"
    assert make_settings(tmp_path, vision_model="gpt-6-luna").ocr_model == "gpt-6-luna"
    luna = make_settings(tmp_path, ocr_model="gpt-6-luna", usage_fallback_path=tmp_path / "usage.jsonl")
    assert config_fingerprint(luna) != config_fingerprint(make_settings(tmp_path))
    fake = FakeOpenAI(text_response("Words."))
    AIClient(luna, MongoStore(db), fake).ocr_page("data:image/png;base64,AAAA", ctx=UsageContext())
    assert fake.calls[0][1]["model"] == db.api_usage.find_one()["model"] == "gpt-6-luna"
    with pytest.raises(ValidationError, match="no price for model"):
        make_settings(tmp_path, ocr_model="gpt-unpriced")


# --- ingest ---


def ingest(client, content=HYBRID, **fields):
    return client.post(
        "/api/v1/documents/ingest",
        headers=INGEST_HEADERS,
        data={"project_id": "demo", "source_id": "doc-scan", **fields},
        files={"file": ("scan.pdf", content)},
    )


def job_of(db, response):
    return db.jobs.find_one({"_id": response.json()["job_id"]})


def ocr_calls(fake_openai):
    return [kwargs for endpoint, kwargs in fake_openai.calls if endpoint == "responses.create"]


def test_a_scanned_page_is_transcribed_cached_and_indexed_as_text(client, db, fake_openai):
    fake_openai.results = [text_response(TRANSCRIPT), embed_inputs]
    job = job_of(db, ingest(client))
    assert job["status"] == "succeeded"
    assert job["counts"]["ocr"] == {**NO_OCR, "detected": 1, "transcribed": 1}
    assert job["counts"]["by_type"] == {"text": 2, "table": 0, "figure": 0}
    [call] = ocr_calls(fake_openai)
    assert call["input"][0]["content"][0]["text"] == OCR_PROMPT
    assert call["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")

    parent = db.parents.find_one({"locator.ocr": True})
    assert (parent["content_type"], parent["locator"]) == ("text", {"page": 2, "ocr": True})
    assert parent["text"] == f"scan.pdf | page 2\n{TRANSCRIPT}"
    assert db.chunks.find_one({"parent_id": parent["_id"]})["content_type"] == "text"
    [row] = db.api_usage.find({"operation": "ocr"})
    assert row["job_id"] == job["_id"]
    [cached] = db.figure_summaries.find()
    assert cached["_id"] == ingest_module.ocr_key(cached["image_hash"], "gpt-6.1-terra")
    assert (cached["kind"], cached["prompt_sha"], cached["summary"]) == ("ocr", OCR_PROMPT_SHA, TRANSCRIPT)
    summary = client.get("/api/v1/usage/summary", params={"operation": "ocr"}, headers=INGEST_HEADERS).json()
    assert summary["totals"]["calls"] == 1

    # A forced re-ingest reads the transcription from the cache: no OCR call, $0.
    fake_openai.results = [embed_inputs]
    again = job_of(db, ingest(client, force="true"))
    assert again["counts"]["ocr"] == {**NO_OCR, "detected": 1, "cached": 1}
    assert len(ocr_calls(fake_openai)) == 1
    assert db.api_usage.count_documents({"operation": "ocr"}) == 1
    assert db.parents.find_one({"locator.ocr": True, "ingest_id": again["_id"]})["text"].endswith(TRANSCRIPT)


def test_the_ocr_cap_transcribes_pages_in_order_once_per_image_and_warns(make_client, db, fake_openai):
    client = make_client(max_ocr_pages_per_ingest=1)
    fake_openai.results = [text_response("Pattern twenty."), embed_inputs]
    content = build(scan_page, lambda document: scan_page(document, square=10), scan_page)
    job = job_of(db, ingest(client, content))
    assert job["status"] == "succeeded"
    # pages 1 and 3 share their pixels (one call); page 2 is past the cap
    assert job["counts"]["ocr"] == {**NO_OCR, "detected": 3, "transcribed": 2, "skipped_cap": 1}
    assert len(ocr_calls(fake_openai)) == 1
    assert sorted(parent["locator"]["page"] for parent in db.parents.find()) == [1, 3]
    assert db.sources.find_one({"_id": "doc-scan"})["warnings"] == [
        "1 scanned page(s) were not transcribed: the OCR cap is 1 pages per ingest."
    ]


def test_a_failed_transcription_warns_and_the_job_still_succeeds(client, db, fake_openai):
    fake_openai.results = [status_error(openai.InternalServerError, 500, "Server error."), embed_inputs]
    job = job_of(db, ingest(client))
    assert job["status"] == "succeeded"
    assert job["counts"]["ocr"] == {**NO_OCR, "detected": 1, "failed": 1}
    assert db.sources.find_one({"_id": "doc-scan"})["warnings"] == [
        "Scanned page 2 could not be transcribed (UpstreamUnavailableError); it is not indexed."
    ]
    assert db.parents.count_documents({"locator.ocr": True}) == db.figure_summaries.count_documents({}) == 0
    assert [row["status"] for row in db.api_usage.find({"operation": "ocr"})] == ["error"]
