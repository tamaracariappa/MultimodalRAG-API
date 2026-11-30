"""Office extractors (.pptx, .xlsx, .docx): units, locators, tables, the shared media noise rules
(app/extractors/ooxml.py), safe rendering and the flat chunks they become. Offline."""

import io

import docx
import numpy as np
import pytest
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from PIL import Image

from app.extractors import EXTRACT, RENDER, ooxml
from app.rag import partner_pipeline as pp
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext
from app.storage.mongo_store import MongoStore
from factories import book_xlsx_bytes, checker_png, deck_pptx_bytes, flat_png, letter_docx_bytes, make_settings
from fake_openai import FakeOpenAI, text_response


def saved(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def extract(tmp_path, name, data):
    path = saved(tmp_path, name, data)
    return EXTRACT[path.suffix[1:]](path, name, make_settings(tmp_path / "uploads")), path


def reasons(extraction):
    return [(skip.page, skip.kind, skip.reason) for skip in extraction.skips]


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def qr_png():
    """25x25 modules: three finder patterns and seeded noise, as tests/test_figures.py draws them."""
    grid = np.random.default_rng(1).random((25, 25)) < 0.5
    finder = np.ones((7, 7), bool)
    finder[1:6, 1:6] = False
    finder[2:5, 2:5] = True
    for y, x in ((0, 0), (0, 18), (18, 0)):
        grid[max(y - 1, 0) : y + 8, max(x - 1, 0) : x + 8] = False
        grid[y : y + 7, x : x + 7] = finder
    return png(np.pad(np.kron(~grid, np.ones((8, 8))) * 255, 32, constant_values=255))


# --- pptx ---


def test_pptx_slides_become_text_tables_and_filtered_pictures(tmp_path):
    extraction, path = extract(tmp_path, "deck.pptx", deck_pptx_bytes())
    locator = {"slide": 1, "title": "Revenue overview"}
    assert extraction.units == 5
    assert [(text.unit, text.locator, text.text) for text in extraction.texts] == [
        (1, locator, "Revenue overview\n\nRevenue grew in Europe.\n\nSpeaker notes: Mention the EU.")
    ]
    [table] = extraction.tables
    assert (table.unit, table.header, table.rows, table.lead_in, table.locator) == (
        1, ["Region", "Q1"], [["EU", "1.2"]], "Revenue overview", locator | {"table": 1},
    )  # fmt: skip
    [figure] = extraction.figures  # the grouped picture, once
    assert (figure.unit, figure.locator, figure.figure_locator["kind"], figure.area) == (1, locator, "ooxml_media", 40000.0)
    assert figure.figure_locator["zip_member"].startswith("ppt/media/")
    assert figure.caption == "Revenue overview Revenue grew in Europe. Speaker notes: Mention the EU."
    assert RENDER["pptx"](path, figure.figure_locator) == checker_png()
    assert reasons(extraction) == [
        (1, "media", "duplicate"),
        (2, "media", "boilerplate_repeated"),
        (3, "media", "boilerplate_repeated"),
        (4, "media", "boilerplate_repeated"),
        (5, "media", "too_small"),
    ]


# --- xlsx ---


def test_xlsx_sheets_become_trimmed_tables_and_media_follows_the_last_sheet(tmp_path):
    extraction, path = extract(tmp_path, "book.xlsx", book_xlsx_bytes())
    assert (extraction.units, extraction.texts) == (2, [])
    [table] = extraction.tables  # the empty sheet makes nothing
    assert (table.unit, table.header, table.rows, table.lead_in, table.locator) == (
        1, ["Region", "Q1"], [["EU", "1.2"], ["US", "2"]], "Sheet: Revenue", {"sheet": "Revenue"},
    )  # fmt: skip
    [figure] = extraction.figures
    assert (figure.unit, figure.locator, figure.caption) == (2, {"image": 1}, "picture 1 in book.xlsx")
    assert figure.figure_locator == {"kind": "ooxml_media", "zip_member": "xl/media/image1.png"}
    with Image.open(io.BytesIO(RENDER["xlsx"](path, figure.figure_locator))) as image:
        assert image.size == (200, 200)


# --- docx ---


def test_docx_sections_tables_and_captioned_pictures_in_reading_order(tmp_path):
    extraction, path = extract(tmp_path, "letter.docx", letter_docx_bytes())
    assert extraction.units == 3
    assert [(text.unit, text.locator, text.heading_path, text.text) for text in extraction.texts] == [
        (1, {"section": 1}, (), "Preamble text."),
        (2, {"section": 2}, ("Results",), "Revenue grew.\n\nTable 1: Revenue by region"),
        (3, {"section": 3}, ("Results", "Details"), "Figure 1: Checker pattern"),
    ]
    [table] = extraction.tables
    assert (table.unit, table.header, table.rows, table.lead_in, table.locator) == (
        2, ["Region", "Q1"], [["EU", "1.2"]], "Table 1: Revenue by region", {"section": 2, "table": 1},
    )  # fmt: skip
    [figure] = extraction.figures
    assert (figure.unit, figure.locator, figure.caption) == (3, {"section": 3}, "Details Figure 1: Checker pattern")
    assert RENDER["docx"](path, figure.figure_locator) == checker_png()
    assert reasons(extraction) == [(3, "media", "too_small")]


def test_docx_titles_consecutive_headings_and_content_controls(tmp_path):
    document = docx.Document()
    document.add_heading("Annual report", 0)  # style Title: level 1
    document.add_heading("Scope", 2)  # no content in between: one section, both headings
    document.add_paragraph("Covers every region.")
    control = parse_xml(
        f"<w:sdt {nsdecls('w')}><w:sdtContent><w:p><w:r><w:t>Inside a content control.</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt>"
    )
    document.element.body.insert(len(document.element.body) - 1, control)  # before the final sectPr
    document.add_picture(io.BytesIO(checker_png()))  # last: no text after it, no text before it in its run
    buffer = io.BytesIO()
    document.save(buffer)
    extraction, _ = extract(tmp_path, "report.docx", buffer.getvalue())
    assert [(text.unit, text.heading_path, text.text) for text in extraction.texts] == [
        (1, ("Annual report", "Scope"), "Covers every region.\n\nInside a content control.")
    ]
    [figure] = extraction.figures
    assert figure.caption == "Inside a content control."


def test_a_docx_without_text_or_pictures_extracts_nothing(tmp_path):
    buffer = io.BytesIO()
    docx.Document().save(buffer)
    extraction, _ = extract(tmp_path, "empty.docx", buffer.getvalue())
    assert (extraction.units, extraction.texts, extraction.tables, extraction.figures) == (1, [], [], [])


# --- the shared media rules ---


def placement(data, unit=1, member="word/media/image1.png"):
    return ooxml.Placement(unit, member, data, {"section": unit}, "caption")


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (flat_png((100, 100)), "blank"),
        (png(np.pad(np.zeros((2, 2)), 99, constant_values=255)), "near_blank"),
        (flat_png((2000, 50), "black"), "extreme_aspect"),
        (flat_png((31, 200), "black"), "too_small"),
        (qr_png(), "qr_code"),
        (b"<svg xmlns='http://www.w3.org/2000/svg'/>", "unsupported_format"),
    ],
    ids=["flat", "near-blank", "extreme-aspect", "too-small", "qr-code", "svg"],
)
def test_noise_pictures_are_skipped_with_their_reason(data, reason):
    kept, skipped = ooxml.media_figures([placement(data)])
    assert (kept, [skip.reason for skip in skipped]) == ([], [reason])


def test_a_decompression_bomb_is_skipped(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # 200x200 is far over twice the limit
    _, skipped = ooxml.media_figures([placement(checker_png())])
    assert [skip.reason for skip in skipped] == ["too_large"]


def test_ink_shaped_only_by_alpha_is_a_figure():
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (16, 0, 48, 64))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    [figure], skipped = ooxml.media_figures([placement(buffer.getvalue())])
    assert (skipped, figure.area) == ([], 64 * 64)


def test_repeats_across_units_are_boilerplate_and_twice_in_one_unit_a_duplicate():
    logo, chart = checker_png(square=10), checker_png()
    placements = [placement(logo, unit) for unit in (1, 2, 3)] + [placement(chart, 4), placement(chart, 4)]
    kept, skipped = ooxml.media_figures(placements)
    assert [figure.unit for figure in kept] == [4]
    assert [(skip.page, skip.reason) for skip in skipped] == [
        (1, "boilerplate_repeated"),
        (2, "boilerplate_repeated"),
        (3, "boilerplate_repeated"),
        (4, "duplicate"),
    ]


@pytest.mark.parametrize("member", ["../evil.png", "/abs.png", "C:/evil.png", "word\\..\\evil.png", ""])
def test_rendering_refuses_member_names_that_leave_the_archive(tmp_path, member):
    path = saved(tmp_path, "letter.docx", letter_docx_bytes())
    with pytest.raises(ValueError, match="Unsafe zip member"):
        ooxml.render_figure(path, {"kind": "ooxml_media", "zip_member": member})


# --- end to end: flat chunks ---


@pytest.mark.parametrize(
    ("name", "build", "first_lines"),
    [
        (
            "letter.docx",
            letter_docx_bytes,
            [
                "letter.docx | section 1",
                "letter.docx | section 2 | Results",
                "Table (section 2): Table 1: Revenue by region",
                "letter.docx | section 3 | Results > Details",
                "Figure (section 3): A checkerboard.",
            ],
        ),
        ("book.xlsx", book_xlsx_bytes, ["Table (sheet Revenue): Sheet: Revenue", "Figure (image 1): A checkerboard."]),
        (
            "deck.pptx",
            deck_pptx_bytes,
            ["deck.pptx | slide 1", "Table (slide 1): Revenue overview", "Figure (slide 1): A checkerboard."],
        ),
    ],
    ids=["docx", "xlsx", "pptx"],
)
def test_office_files_become_flat_chunks_with_summarised_figures(tmp_path, db, name, build, first_lines):
    settings = make_settings(tmp_path / "uploads", usage_fallback_path=tmp_path / "usage.jsonl")
    path = saved(tmp_path, name, build())
    fake = FakeOpenAI(text_response("A checkerboard."))
    result = pp.extract_partner_chunks(
        path, name, path.suffix[1:], settings=settings, ai=AIClient(settings, MongoStore(db), fake), ctx=UsageContext()
    )
    assert [chunk.chunk_data.split("\n")[0] for chunk in result.chunks] == first_lines
    assert result.counts["figures"]["summarized"] == 1
    [(_, request)] = fake.calls
    assert request["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
