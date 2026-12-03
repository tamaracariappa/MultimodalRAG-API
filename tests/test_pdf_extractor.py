"""PDF extraction (PLAN.md §5.3, §5.4): table cells are not prose, lead-ins and captions, the
fallback label, the PDF_FIND_TABLES switch, page locators and figure rendering."""

import io

import pymupdf
import pytest
from PIL import Image

from app.extractors import figures, pdf
from app.rag.partner_pipeline import flat_chunks
from app.validation.uploads import MUPDF_LOCK
from factories import TABLE_ROWS, make_settings, pdf_bytes, report_pdf_bytes, soft_mask_pdf_bytes


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(report_pdf_bytes())
    return path


@pytest.fixture
def scan(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(soft_mask_pdf_bytes())
    return path


def extract(path, **overrides):
    return pdf.extract(path, path.name, make_settings(path.parent, **overrides))


def calls(monkeypatch, owner, name):
    """The 1-based page and keyword arguments of every owner.name call; each call still runs."""
    seen = []
    original = getattr(owner, name)

    def spy(page, *args, **kwargs):
        seen.append((page.number + 1, kwargs))
        return original(page, *args, **kwargs)

    monkeypatch.setattr(owner, name, spy)
    return seen


def test_pages_without_drawings_skip_the_table_and_vector_passes(tmp_path, monkeypatch):
    tables, vectors = calls(monkeypatch, pymupdf.Page, "find_tables"), calls(monkeypatch, figures, "vector_figures")
    path = tmp_path / "prose.pdf"
    path.write_bytes(pdf_bytes(pages=3))
    assert [text.text for text in extract(path).texts] == ["Page 1", "Page 2", "Page 3"]
    assert tables == vectors == []


def test_a_ruled_page_still_runs_the_line_finder_without_layout(report, monkeypatch):
    tables = calls(monkeypatch, pymupdf.Page, "find_tables")
    [table] = extract(report).tables
    assert tables == [(1, {"use_layout": False}), (2, {"use_layout": False})]  # page 2 draws a bar chart
    assert (table.unit, table.header, table.rows) == (1, TABLE_ROWS[0], TABLE_ROWS[1:])


def test_the_mupdf_store_is_emptied_under_the_lock_after_every_page(report, monkeypatch):
    shrinks = []
    monkeypatch.setattr(pymupdf.TOOLS, "store_shrink", lambda percent: shrinks.append((percent, MUPDF_LOCK.locked())))
    extract(report)
    assert shrinks == [(100, True), (100, True)]


def test_pages_tables_and_figures_carry_their_locators(report):
    extraction = extract(report)
    assert extraction.units == 2
    assert [text.locator for text in extraction.texts] == [{"page": 1}, {"page": 2}]
    [table] = extraction.tables
    assert (table.unit, table.locator, table.header, table.rows) == (1, {"page": 1, "table": 1}, TABLE_ROWS[0], TABLE_ROWS[1:])
    raster, vector = extraction.figures
    assert raster.figure_locator == {"kind": "pdf_raster", "page": 2, "xref": raster.figure_locator["xref"], "bbox": [72.0, 100.0, 272.0, 300.0]}
    assert (vector.figure_locator["kind"], vector.figure_locator["page"]) == ("pdf_vector", 2)
    assert vector.figure_locator["render_dpi"] == pdf.VECTOR_DRAWING_DPI
    assert raster.locator == vector.locator == {"page": 2}
    assert raster.area == 200 * 200 > vector.area
    # The table's rulings are drawings too: accounted for, never dropped silently.
    assert [(s.page, s.kind, s.reason) for s in extraction.skips] == [(1, "vector", "inside_table_or_image")]


def test_table_cells_are_not_indexed_twice(report):
    page_one = extract(report).texts[0].text
    assert page_one.startswith("Quarterly report\n\nRevenue grew")
    assert "Table 1: Revenue by region" in page_one
    assert not any(cell in page_one for cell in ("Region", "EU", "1.4", "2.3"))


def test_table_lead_in_is_the_text_printed_above_it(report):
    [table] = extract(report).tables
    assert table.lead_in.startswith("Quarterly report Revenue grew")
    assert table.lead_in.endswith("Table 1: Revenue by region")
    [chunk] = flat_chunks("report.pdf", [], [table], [], [])
    assert chunk.chunk_data.startswith("Table (page 1): Quarterly report")
    assert "Table 1: Revenue by region\n| Region | Q1 | Q2 |\n|---|---|---|\n| EU | 1.2 | 1.4 |" in chunk.chunk_data


def test_figure_captions_take_the_text_before_and_after(report):
    raster, vector = extract(report).figures
    assert raster.caption.startswith("The checker figure below shows the test pattern. Figure 1: Checker pattern")
    assert vector.caption.endswith("Figure 2: Revenue bars by quarter.")


def test_a_wordless_page_falls_back_to_a_label(scan):
    extraction = extract(scan)
    assert extraction.texts == []
    assert [figure.caption for figure in extraction.figures] == ["figure on page 1 of scan.pdf"]


def test_find_tables_switched_off_keeps_the_cells_as_prose(report):
    extraction = extract(report, pdf_find_tables=False)
    assert extraction.tables == []
    assert "EU" in extraction.texts[0].text
    assert "inside_table_or_image" not in {skip.reason for skip in extraction.skips}


def test_figures_render_at_native_resolution_or_their_dpi(report):
    raster, vector = extract(report).figures
    native = Image.open(io.BytesIO(pdf.render_figure(report, raster.figure_locator)))
    assert (native.format, native.size) == ("PNG", (200, 200))
    drawn = Image.open(io.BytesIO(pdf.render_figure(report, vector.figure_locator)))
    x0, y0, x1, y1 = vector.figure_locator["bbox"]
    assert drawn.format == "PNG"
    assert drawn.size == pytest.approx(((x1 - x0) * 180 / 72, (y1 - y0) * 180 / 72), abs=2)


def test_a_soft_mask_becomes_the_rendered_alpha_channel(scan):
    [figure] = extract(scan).figures
    image = Image.open(io.BytesIO(pdf.render_figure(scan, figure.figure_locator)))
    assert image.mode in ("LA", "RGBA")
    assert image.getchannel("A").getextrema() == (0, 255)
