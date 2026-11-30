"""Chunking helpers behind the flat partner chunks: cleaning, header lines, separator-aware windows,
Markdown rows and how every unit kind is named."""

import pytest

from app.rag import chunking
from app.rag.chunking import HEADER_MAX_CHARS

SENTENCE = "Revenue grew twelve percent in the quarter while costs stayed flat. "


def test_clean_strips_controls_and_squashes_spaces_but_keeps_paragraphs():
    assert chunking.clean("  a\x00b \t c \r\n\n\n\nd  ") == "a b c\n\nd"


def test_header_names_the_file_the_unit_and_the_heading_path():
    assert chunking.header("report.pdf", {"page": 7}, ("3 Results", "3.2 Revenue")) == "report.pdf | page 7 | 3 Results > 3.2 Revenue"
    assert chunking.header("diagram.png", {"image": True}) == "diagram.png | image"
    assert chunking.header("deck.pptx", {"slide": 2, "title": "Intro"}) == "deck.pptx | slide 2"
    assert len(chunking.header("a" * 300 + ".pdf", {"page": 1})) == HEADER_MAX_CHARS


def test_windows_fit_and_overlap_on_word_boundaries():
    windows = chunking.split_text(SENTENCE * 100, 1500, 200)
    assert len(windows) > 3
    assert all(len(window) <= 1500 for window in windows)
    for previous, window in zip(windows, windows[1:]):
        assert window.startswith("Revenue")  # cut after a separator, never mid-word
        first_sentence = window[: window.index(". ") + 1]
        assert first_sentence in previous[-(200 + len(SENTENCE)) :]  # the overlap repeats the tail


def test_paragraph_breaks_are_preferred_and_long_words_hard_cut():
    assert chunking.split_text("a" * 900 + "\n\n" + "b" * 900, 1500, 200) == ["a" * 900, "b" * 900]
    assert chunking.split_text("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


def test_cells_stay_on_one_line_with_pipes_escaped():
    assert chunking._row(["A|B", "line\none", "tab\x00"]) == "| A\\|B | line one | tab |"


def test_batches_keep_whole_rows_and_at_least_one_per_batch():
    rows = ["x" * 40] * 5
    assert chunking._batches(rows, 10, 100) == [["x" * 40] * 2] * 2 + [["x" * 40]]
    assert chunking._batches(["y" * 500], 10, 100) == [["y" * 500]]  # a lone long row stays whole
    assert chunking._batches([], 10, 100) == [[]]


@pytest.mark.parametrize(
    ("locator", "label"),
    [
        ({"page": 7}, "page 7"),
        ({"page": 1, "table": 2}, "page 1"),
        ({"page": 2, "ocr": True}, "page 2"),
        ({"slide": 3, "title": "Intro"}, "slide 3"),
        ({"slide": 3, "title": "Intro", "table": 1}, "slide 3"),
        ({"sheet": "Revenue"}, "sheet Revenue"),
        ({"section": 2}, "section 2"),
        ({"section": 2, "table": 1}, "section 2"),
        ({"table": 4}, "table 4"),
        ({"image": True}, "image"),
        ({"image": 1}, "image 1"),
        ({"image": 3}, "image 3"),
        ({}, "image"),
    ],
)
def test_every_unit_kind_has_a_label(locator, label):
    assert chunking.locator_label(locator) == label
