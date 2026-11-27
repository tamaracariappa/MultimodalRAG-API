"""Figure extraction on synthetic pages: what is kept, what is skipped and why.

Ported from the base repo (a864700, tests/test_figures.py) with unchanged expectations. Only the
imports changed, and AC303 calls app.extractors.pdf.extract where the base test called
pipeline.partition_document. Fast and offline - every PDF is built in memory with PyMuPDF.
"""

import numpy as np
import pymupdf

from app.extractors import figures, pdf
from factories import make_settings

PROSE = (
    "This paragraph explains the method in ordinary sentences and is long "
    "enough that it can only be prose, never a label of the figure."
)


def _pixmap(array):
    array = np.ascontiguousarray(array, np.uint8)
    return pymupdf.Pixmap(pymupdf.csGRAY, array.shape[1], array.shape[0], array.tobytes(), 0)


def _checker(side, square):
    return np.indices((side, side)).sum(axis=0) // square % 2 * 255


def _rasters(page):
    skipped = []
    infos = page.get_image_info(xrefs=True)
    return figures.raster_figures(page, infos, set(), skipped), skipped


def _vectors(page):
    skipped = []
    return figures.vector_figures(page, [], skipped, dpi=72), skipped


def _reasons(skipped):
    return sorted(skip.reason for skip in skipped)


def _qr_grid():
    """25x25 modules: three finder patterns and seeded noise for the data."""
    grid = np.random.default_rng(1).random((25, 25)) < 0.5
    finder = np.ones((7, 7), bool)
    finder[1:6, 1:6] = False
    finder[2:5, 2:5] = True
    for y, x in ((0, 0), (0, 18), (18, 0)):
        grid[max(y - 1, 0) : y + 8, max(x - 1, 0) : x + 8] = False
        grid[y : y + 7, x : x + 7] = finder
    return grid


def test_ac301_noisy_white_jpeg_dropped_sparse_plot_kept():
    noise = 245 + np.random.default_rng(0).integers(0, 11, (200, 200))
    plot = np.full((200, 200), 255)
    plot[180:182, 20:180] = 0  # x axis
    plot[20:180, 20:22] = 0  # y axis
    xs = np.arange(22, 180)
    plot[200 - xs, xs] = 0  # a one-pixel data line
    assert 0.015 < (plot < 160).mean() < 0.025  # about 2% ink

    page = pymupdf.open().new_page()
    page.insert_image(pymupdf.Rect(50, 50, 250, 250), stream=_pixmap(noise).tobytes("jpeg"))
    page.insert_image(pymupdf.Rect(50, 300, 250, 500), pixmap=_pixmap(plot))
    kept, skipped = _rasters(page)
    assert [r["bbox"][1] for r in kept] == [300]
    assert _reasons(skipped) == ["near_blank"]


def test_ac302_raster_and_vector_qr_codes_are_skipped():
    grid = _qr_grid()
    page = pymupdf.open().new_page()
    image = np.pad(np.kron(~grid, np.ones((8, 8))) * 255, 32, constant_values=255)
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=_pixmap(image))
    shape = page.new_shape()
    for y, x in zip(*np.nonzero(grid)):
        shape.draw_rect(pymupdf.Rect(300 + 4 * x, 300 + 4 * y, 304 + 4 * x, 304 + 4 * y))
        shape.finish(fill=(0, 0, 0), color=None)
    shape.commit()

    kept, skipped = _rasters(page)
    assert kept == [] and _reasons(skipped) == ["qr_code"]
    kept, skipped = _vectors(page)  # stray modules split off are skipped too
    assert kept == [] and "qr_code" in _reasons(skipped)


def test_ac303_logo_on_three_pages_is_boilerplate_on_two_kept(tmp_path):
    every_page, two_pages = _pixmap(_checker(64, 8)), _pixmap(_checker(64, 16))
    document = pymupdf.open()
    for number in range(3):
        page = document.new_page()
        page.insert_image(pymupdf.Rect(40, 40, 120, 120), pixmap=every_page)
        if number < 2:
            page.insert_image(pymupdf.Rect(40, 200, 120, 280), pixmap=two_pages)
    document.save(tmp_path / "logos.pdf")

    extraction = pdf.extract(tmp_path / "logos.pdf", "logos.pdf", make_settings(tmp_path, pdf_find_tables=False))
    assert [(f.unit, f.figure_locator["bbox"][1]) for f in extraction.figures] == [(1, 200), (2, 200)]
    assert [(s.page, s.reason) for s in extraction.skips] == [(n, "boilerplate_repeated") for n in (1, 2, 3)]


def test_ac304_icon_and_divider_are_skipped():
    page = pymupdf.open().new_page()
    page.insert_image(pymupdf.Rect(40, 40, 56, 56), pixmap=_pixmap(_checker(16, 2)))
    page.insert_image(pymupdf.Rect(40, 100, 540, 103), pixmap=_pixmap(np.zeros((3, 500))))
    kept, skipped = _rasters(page)
    assert kept == [] and _reasons(skipped) == ["extreme_aspect", "too_small"]


def test_ac305_fragmented_flowchart_is_one_figure_without_its_paragraph():
    page = pymupdf.open().new_page()
    page.insert_text((50, 80), PROSE[:70], fontsize=10)
    page.insert_text((50, 92), PROSE[70:], fontsize=10)
    shape = page.new_shape()
    boxes = [pymupdf.Rect(60 + 120 * i, 104, 140 + 120 * i, 144) for i in range(4)]
    for i, box in enumerate(boxes):
        shape.draw_rect(box)
        shape.finish(color=(0, 0, 0))
        page.insert_text((box.x0 + 18, box.y0 + 24), f"Step {i + 1}", fontsize=10)
        if i < 3:  # an arrow that stops 5pt short of both boxes
            shape.draw_line((box.x1 + 5, 124), (box.x1 + 35, 124))
            shape.draw_polyline([(box.x1 + 29, 121), (box.x1 + 35, 124), (box.x1 + 29, 127)])
            shape.finish(color=(0, 0, 0), fill=(0, 0, 0))
    shape.commit()
    page.insert_text((60, 164), "Figure 1: Four steps", fontsize=10)

    kept, _ = _vectors(page)
    assert len(kept) == 1
    bbox = pymupdf.Rect(kept[0]["bbox"])
    assert all(box in bbox for box in boxes)
    assert bbox.y0 > 94  # the paragraph above is not part of the figure
    assert bbox.y1 >= 164  # its caption line is


def test_ac306_prose_between_two_diagrams_keeps_them_apart():
    page = pymupdf.open().new_page()
    shape = page.new_shape()
    for top in (100, 184):
        shape.draw_rect(pymupdf.Rect(60, top, 260, top + 60))
        shape.finish(color=(0, 0, 0))
        shape.draw_line((60, top), (260, top + 60))
        shape.finish(color=(0, 0, 0))
        shape.draw_line((60, top + 60), (260, top))
        shape.finish(color=(0, 0, 0))
    shape.commit()
    words = (PROSE + " " + PROSE).split()[:40]
    page.insert_text((60, 171), " ".join(words[:20]), fontsize=6)
    page.insert_text((60, 179), " ".join(words[20:]), fontsize=6)

    kept, _ = _vectors(page)
    assert [round(r["bbox"][1]) for r in kept] == [96, 180]


def test_ac307_page_border_and_header_footer_rules_are_not_figures():
    page = pymupdf.open().new_page()
    page.draw_rect(page.rect + (10, 10, -10, -10))
    page.draw_line((50, 30), (545, 30))
    page.draw_line((50, 812), (545, 812))
    kept, skipped = _vectors(page)
    assert kept == []
    assert _reasons(skipped) == ["header_footer_rule", "header_footer_rule", "page_border"]


def test_ac308_text_traced_as_paths_is_not_a_figure():
    page = pymupdf.open().new_page()
    page.insert_text((60, 100), "Outlined text traced over its own words", fontsize=24)
    shape = page.new_shape()
    for x0, y0, _, y1, *_ in page.get_text("words"):
        for k in range(3):
            shape.draw_rect(pymupdf.Rect(x0 + 2 + 6 * k, y0 + 4, x0 + 6 + 6 * k, y1 - 4))
            shape.finish(fill=(0, 0, 0), color=None)
    shape.commit()
    kept, skipped = _vectors(page)
    assert kept == [] and set(_reasons(skipped)) == {"text_glyphs"}


def test_ac309_soft_mask_kept_flat_dropped_every_placement_accounted():
    # Black ink whose shape lives only in the soft mask is a real figure.
    w = h = 40
    alpha = [255 if 10 <= i % w < 30 else 0 for i in range(w * h)]
    ink = pymupdf.Pixmap(pymupdf.csRGB, w, h, b"".join(bytes((0, 0, 0, a)) for a in alpha), 1)
    # White, not black: get_image_info matches xrefs by pixel digest, so two
    # identical black bases would both report the same xref.
    flat = pymupdf.Pixmap(pymupdf.csRGB, w, h, b"\xff" * (w * h * 3), 0)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_image(pymupdf.Rect(0, 0, 100, 100), pixmap=ink)
    page.insert_image(pymupdf.Rect(0, 200, 100, 300), pixmap=flat)
    page.insert_image(pymupdf.Rect(0, 400, 100, 500), pixmap=ink)  # placed twice
    kept, skipped = _rasters(page)
    assert [document.xref_get_key(r["xref"], "SMask")[0] for r in kept] == ["xref"]
    assert _reasons(skipped) == ["blank", "duplicate"]
    assert len(kept) + len(skipped) == len(page.get_image_info())


def test_solid_bar_chart_with_outside_labels_survives_lone_fill_does_not():
    page = pymupdf.open().new_page()
    shape = page.new_shape()
    for i, height in enumerate((60, 90, 40, 75)):
        x = 100 + 30 * i
        shape.draw_rect(pymupdf.Rect(x, 300 - height, x + 20, 300))
        shape.finish(fill=(0.2, 0.4, 0.8), color=None)
        page.insert_text((x + 6, 312), "ABCD"[i], fontsize=9)
    shape.draw_circle((450, 600), 15)  # an ornament with no words near it
    shape.finish(fill=(0.9, 0.5, 0.1), color=None)
    shape.commit()
    kept, skipped = _vectors(page)
    assert [r["drawing_count"] for r in kept] == [4]
    assert _reasons(skipped) == ["decorative_fill"]


def test_dense_scatter_is_thinned_but_keeps_every_marker():
    rng = np.random.default_rng(2)
    page = pymupdf.open().new_page()
    shape = page.new_shape()
    shape.draw_line((80, 380), (300, 380))
    shape.draw_line((80, 380), (80, 200))
    shape.finish(color=(0, 0, 0))
    for row in range(65):
        for column in range(80):
            x, y = 82 + 2.5 * column + rng.uniform(-0.4, 0.4), 210 + 2.5 * row
            shape.draw_rect(pymupdf.Rect(x, y, x + 1, y + 1))
            shape.finish(fill=(0, 0, 0), color=None)
    shape.commit()
    assert len(page.get_cdrawings()) > figures.DENSE_PATHS
    kept, _ = _vectors(page)
    assert [r["drawing_count"] for r in kept] == [5201]
