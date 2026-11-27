"""GET /api/v1/figures/{parent_id} (PLAN.md §4.2): WebP of a live figure, ETag and 304, the read
guard, originals verified before rendering, and the in-memory LRU."""

import io
from pathlib import Path

import pytest
from PIL import Image

from app.api.figures import FigureCache
from app.extractors import RENDER
from factories import INGEST_HEADERS, QUERY_HEADERS, report_pdf_bytes, rgba_png_bytes
from fake_openai import embed_inputs, text_response


def ingest(client, content, filename="report.pdf", source_id="doc-pdf-1"):
    return client.post(
        "/api/v1/documents/ingest",
        headers=INGEST_HEADERS,
        data={"project_id": "demo", "source_id": source_id},
        files={"file": (filename, content)},
    )


def get(client, parent, headers=QUERY_HEADERS):
    return client.get(f"/api/v1/figures/{parent['_id']}", headers=headers)


def error_of(response):
    return response.status_code, response.json()["error"]["code"]


@pytest.fixture
def raster(client, db, fake_openai):
    """The raster figure parent of a freshly ingested report."""
    fake_openai.results = [text_response("One."), text_response("Two."), embed_inputs]
    ingest(client, report_pdf_bytes())
    return db.parents.find_one({"figure_locator.kind": "pdf_raster"})


@pytest.mark.parametrize("headers", [QUERY_HEADERS, INGEST_HEADERS], ids=["query-key", "ingest-key"])
def test_a_live_figure_is_webp_for_either_scope(client, raster, headers):
    response = get(client, raster, headers)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    assert response.headers["etag"] == f'"{raster["_id"]}-w1600q85"'
    assert response.headers["cache-control"] == "private, max-age=3600"
    image = Image.open(io.BytesIO(response.content))
    assert (image.format, image.size) == ("WEBP", (200, 200))


def test_a_matching_etag_answers_304(client, raster):
    etag = get(client, raster).headers["etag"]
    response = get(client, raster, {**QUERY_HEADERS, "If-None-Match": etag})
    assert (response.status_code, response.content, response.headers["etag"]) == (304, b"", etag)


def test_a_missing_key_is_401(client, raster):
    assert get(client, raster, {}).status_code == 401


@pytest.mark.parametrize(("parent_id", "status", "code"), [("f" * 32, 404, "figure_not_found"), ("not-hex", 422, "validation_error")])
def test_unknown_or_malformed_ids(client, parent_id, status, code):
    assert error_of(get(client, {"_id": parent_id})) == (status, code)


def test_a_text_parent_is_not_a_figure(client, db, raster):
    assert error_of(get(client, db.parents.find_one({"content_type": "text"}))) == (404, "figure_not_found")


def test_a_superseded_figure_is_not_found(client, db, fake_openai, raster):
    fake_openai.results = [embed_inputs]  # the new version's figures are cached
    ingest(client, report_pdf_bytes("Revenue fell in every region this quarter."))
    assert error_of(get(client, raster)) == (404, "figure_not_found")
    assert get(client, db.parents.find_one({"figure_locator.kind": "pdf_raster"})).status_code == 200


def test_rows_of_an_inactive_version_are_hidden_before_any_cleanup(client, db, raster):
    db.sources.update_one({"_id": "doc-pdf-1"}, {"$set": {"active_ingest_id": "e" * 32}})
    assert error_of(get(client, raster)) == (404, "figure_not_found")
    db.sources.delete_one({"_id": "doc-pdf-1"})
    assert error_of(get(client, raster)) == (404, "figure_not_found")


def test_a_removed_original_is_figure_unavailable(client, raster):
    Path(raster["storage_ref"]["path"]).unlink()
    assert error_of(get(client, raster)) == (404, "figure_unavailable")


def test_a_changed_original_is_figure_unavailable(client, raster):
    Path(raster["storage_ref"]["path"]).write_bytes(b"%PDF-1.4 not the ingested bytes")
    assert error_of(get(client, raster)) == (404, "figure_unavailable")


def test_repeated_requests_are_rendered_once(client, raster, monkeypatch):
    renders = []
    render = RENDER["pdf"]
    monkeypatch.setitem(RENDER, "pdf", lambda path, locator: renders.append(locator) or render(path, locator))
    first, second = get(client, raster), get(client, raster)
    assert first.content == second.content
    assert renders == [raster["figure_locator"]]


def test_the_cache_evicts_the_least_recently_used():
    cache = FigureCache(max_items=2)
    cache.put(("a",), b"A")
    cache.put(("b",), b"B")
    assert cache.get(("a",)) == b"A"  # now the most recently used
    cache.put(("c",), b"C")
    assert (cache.get(("a",)), cache.get(("b",)), cache.get(("c",))) == (b"A", None, b"C")


def test_an_image_figure_is_downscaled_to_1600(client, db, fake_openai):
    fake_openai.results = [text_response("A red banner."), embed_inputs]
    ingest(client, rgba_png_bytes((2000, 500)), "banner.png", "img-1")
    response = get(client, db.parents.find_one({"source_id": "img-1"}))
    image = Image.open(io.BytesIO(response.content))
    assert (response.status_code, image.format, image.size) == (200, "WEBP", (1600, 400))
