"""Standalone images: one figure per file, the noise gate before any vision call (blank, QR-only and
low-information images are permanent skips), and normalisation in memory only."""

import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from app.errors import AppError
from app.extractors import image
from app.extractors.base import VISION_MAX_EDGE, prepare_for_vision
from app.rag import partner_pipeline as pp
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext
from app.storage.partner_store import is_permanent_skip
from factories import checker_png, exif_jpeg_bytes, flat_png, image_bytes, make_settings, png, qr_png, rgba_png_bytes
from fake_openai import FakeOpenAI, text_response


def opened(data):
    return Image.open(io.BytesIO(data))


def saved(tmp_path, data, name="diagram.png"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def block_png():
    """Ink with almost no edges: one large black square in a large white field."""
    array = np.full((1000, 1000), 255, np.uint8)
    array[:300, :300] = 0
    return png(array)


def test_an_image_is_one_figure_keyed_by_its_bytes(tmp_path):
    data = rgba_png_bytes()
    path = saved(tmp_path, data, "stored.png")
    extraction = image.extract(path, "diagram.png", make_settings(tmp_path))
    assert (extraction.units, extraction.texts, extraction.tables, extraction.skips) == (1, [], [], [])
    [figure] = extraction.figures
    assert (figure.figure_locator, figure.locator) == ({"kind": "image"}, {"image": True})
    assert (figure.caption, figure.area) == ("image file diagram.png", 64 * 64)
    assert figure.image_hash == hashlib.sha256(data).hexdigest()
    assert image.render_figure(path, figure.figure_locator) == data


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (flat_png((100, 100)), "blank_image"),
        (flat_png((100, 100), "black"), "blank_image"),
        (png(np.pad(np.zeros((2, 2)), 99, constant_values=255)), "blank_image"),
        (qr_png(), "qr_only"),
        (flat_png((31, 200), "black"), "low_information"),
        (flat_png((2000, 50), "black"), "low_information"),
        (block_png(), "low_information"),
    ],
    ids=["white", "black", "near-blank", "qr-code", "too-small", "extreme-aspect", "low-edges"],
)
def test_noise_images_are_refused_before_any_vision_call(tmp_path, data, code):
    fake = FakeOpenAI()  # any call would fail the test
    settings = make_settings(tmp_path / "uploads")
    with pytest.raises(AppError) as refused:
        pp.extract_partner_chunks(
            saved(tmp_path, data), "upload.png", "image", settings=settings, ai=AIClient(settings, fake), ctx=UsageContext()
        )
    assert (refused.value.status_code, refused.value.code) == (400, code)
    assert is_permanent_skip(refused.value)  # skipped, never retried
    assert fake.calls == []


def test_a_real_image_is_described_once_and_becomes_one_chunk(tmp_path):
    fake = FakeOpenAI(text_response("A gray checkerboard."))
    settings = make_settings(tmp_path / "uploads")
    ctx = UsageContext()
    result = pp.extract_partner_chunks(
        saved(tmp_path, checker_png()), "diagram.png", "image", settings=settings, ai=AIClient(settings, fake), ctx=ctx
    )
    assert [chunk.chunk_data for chunk in result.chunks] == ["Figure (image): A gray checkerboard.\nCaption: image file diagram.png"]
    [(endpoint, request)] = fake.calls
    assert endpoint == "responses.create"
    assert request["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
    assert result.counts["figures"]["summarized"] == 1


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
