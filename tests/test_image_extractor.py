"""Standalone images (PLAN.md §5.3, §5.4): one figure per file, normalised in memory only, and the
same bytes under another name reuse the cached summary (base AC403)."""

import hashlib
import io

from PIL import Image

from app.extractors import image
from app.extractors.base import VISION_MAX_EDGE, prepare_for_vision
from factories import DOC_ID, INGEST_HEADERS, OTHER_DOC_ID, exif_jpeg_bytes, image_bytes, make_settings, rgba_png_bytes, seed_document
from fake_openai import embed_inputs, text_response


def opened(data):
    return Image.open(io.BytesIO(data))


def ingest(client, data, filename, document_id):
    return client.post(
        "/api/v1/documents/ingest",
        headers=INGEST_HEADERS,
        data={"document_id": document_id},
        files={"file": (filename, data)},
    )


def test_an_image_is_one_figure_keyed_by_its_bytes(tmp_path):
    data = rgba_png_bytes()
    path = tmp_path / "stored.png"
    path.write_bytes(data)
    extraction = image.extract(path, "diagram.png", make_settings(tmp_path))
    assert (extraction.units, extraction.texts, extraction.tables, extraction.skips) == (1, [], [], [])
    [figure] = extraction.figures
    assert (figure.figure_locator, figure.locator) == ({"kind": "image"}, {"image": True})
    assert (figure.caption, figure.area) == ("image file diagram.png", 64 * 64)
    assert figure.image_hash == hashlib.sha256(data).hexdigest()
    assert image.render_figure(path, figure.figure_locator) == data


def test_exif_rotation_is_applied():
    data, mime = prepare_for_vision(exif_jpeg_bytes((80, 40), orientation=6))
    assert (mime, opened(data).format, opened(data).size) == ("image/jpeg", "JPEG", (40, 80))


def test_transparency_is_flattened_on_white():
    data, mime = prepare_for_vision(rgba_png_bytes())
    flat = opened(data)
    assert (mime, flat.format, flat.mode) == ("image/png", "PNG", "RGB")
    assert (flat.getpixel((5, 5)), flat.getpixel((60, 5))) == ((255, 255, 255), (255, 0, 0))


def test_large_images_are_downscaled_for_vision():
    vision = opened(prepare_for_vision(image_bytes("PNG", (3000, 1000)))[0])
    assert vision.width == VISION_MAX_EDGE and abs(vision.height - 683) <= 1


def test_an_ingested_image_is_one_chunk_and_its_copy_hits_the_cache(client, mongo, db, fake_openai):
    data = rgba_png_bytes()
    seed_document(mongo)
    seed_document(mongo, OTHER_DOC_ID)
    fake_openai.results = [text_response("A red square on white."), embed_inputs]
    assert ingest(client, data, "diagram.png", DOC_ID).status_code == 201

    [row] = db.document_vector_embeddings.find({"documentId": DOC_ID})
    assert row["chunkData"] == "Figure (image): A red square on white.\nCaption: image file diagram.png"
    [vision_request] = [request for endpoint, request in fake_openai.calls if endpoint == "responses.create"]
    assert vision_request["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")

    seen = len(fake_openai.calls)
    fake_openai.results = [embed_inputs]
    copy = ingest(client, data, "copy-of-diagram.png", OTHER_DOC_ID)
    assert copy.json()["counts"]["figures"]["cached"] == 1
    assert [endpoint for endpoint, _ in fake_openai.calls[seen:]] == ["embeddings.create"]
    [copy_row] = db.document_vector_embeddings.find({"documentId": OTHER_DOC_ID})
    assert copy_row["chunkData"] == "Figure (image): A red square on white.\nCaption: image file copy-of-diagram.png"
