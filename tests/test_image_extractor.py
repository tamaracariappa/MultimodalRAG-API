"""Standalone images (PLAN.md §5.3, §5.4): one figure per file, normalised in memory only, and the
same bytes under another name reuse the cached summary (base AC403)."""

import hashlib
import io

from PIL import Image

from app.extractors import image
from app.extractors.base import VISION_MAX_EDGE, encode_webp, prepare_for_vision
from factories import INGEST_HEADERS, exif_jpeg_bytes, image_bytes, make_settings, rgba_png_bytes
from fake_openai import embed_inputs, text_response


def opened(data):
    return Image.open(io.BytesIO(data))


def ingest(client, data, filename, source_id):
    return client.post(
        "/api/v1/documents/ingest",
        headers=INGEST_HEADERS,
        data={"project_id": "demo", "source_id": source_id},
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


def test_large_images_are_downscaled_for_vision_and_clients():
    original = image_bytes("PNG", (3000, 1000))
    vision = opened(prepare_for_vision(original)[0])
    assert vision.width == VISION_MAX_EDGE and abs(vision.height - 683) <= 1
    webp = opened(encode_webp(original, 1600, 85))
    assert webp.format == "WEBP" and webp.width == 1600 and abs(webp.height - 533) <= 1


def test_ingested_image_is_untouched_and_its_copy_hits_the_cache(client, db, fake_openai, upload_dir):
    data = rgba_png_bytes()
    fake_openai.results = [text_response("A red square on white."), embed_inputs]
    assert ingest(client, data, "diagram.png", "img-1").status_code == 202

    [parent] = db.parents.find({"source_id": "img-1"})
    assert (parent["content_type"], parent["locator"], parent["vision_status"]) == ("figure", {"image": True}, "done")
    assert parent["text"] == "diagram.png | image\nA red square on white.\n\nCaption: image file diagram.png"
    [vision_request] = [request for endpoint, request in fake_openai.calls if endpoint == "responses.create"]
    assert vision_request["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
    stored = upload_dir / "img-1" / f"{hashlib.sha256(data).hexdigest()}.png"
    assert stored.read_bytes() == data  # flattened in memory; the original file is never written

    seen = len(fake_openai.calls)
    fake_openai.results = [embed_inputs]
    copy_job = ingest(client, data, "copy-of-diagram.png", "img-2").json()["job_id"]
    assert [endpoint for endpoint, _ in fake_openai.calls[seen:]] == ["embeddings.create"]
    assert db.jobs.find_one({"_id": copy_job})["counts"]["figures"]["cached"] == 1
    [copy] = db.parents.find({"source_id": "img-2"})
    assert copy["text"] == "copy-of-diagram.png | image\nA red square on white.\n\nCaption: image file copy-of-diagram.png"
