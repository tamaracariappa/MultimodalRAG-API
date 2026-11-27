"""Parent-child chunking rules (PLAN.md §5.3)."""

from app.extractors.base import ExtractedTable, ExtractedText, FigureCandidate
from app.rag import chunking
from app.rag.chunking import CHILD_CHARS, CHILD_OVERLAP, FIGURE_MAX_CHARS, HEADER_MAX_CHARS, PARENT_MAX_CHARS

SENTENCE = "Revenue grew twelve percent in the quarter while costs stayed flat. "
HEADER = "report.pdf | page 4\n"


def table(rows, lead_in="Table 2: Revenue by region"):
    return ExtractedTable(4, ["Region", "Revenue"], [list(row) for row in rows], lead_in, {"page": 4, "table": 1})


def figure(caption="Figure 3: Ingestion flow"):
    locator = {"kind": "pdf_vector", "page": 3, "bbox": [0.0, 0.0, 90.0, 60.0], "render_dpi": 180}
    return FigureCandidate(3, locator, {"page": 3}, "hash", caption, 5400.0)


def test_clean_strips_controls_and_squashes_spaces_but_keeps_paragraphs():
    assert chunking.clean("  a\x00b \t c \r\n\n\n\nd  ") == "a b c\n\nd"


def test_header_names_the_file_the_unit_and_the_heading_path():
    assert chunking.header("report.pdf", {"page": 7}, ("3 Results", "3.2 Revenue")) == "report.pdf | page 7 | 3 Results > 3.2 Revenue"
    assert chunking.header("diagram.png", {"image": True}) == "diagram.png | image"
    assert len(chunking.header("a" * 300 + ".pdf", {"page": 1})) == HEADER_MAX_CHARS


def test_windows_fit_and_overlap_on_word_boundaries():
    windows = chunking.split_text(SENTENCE * 100, CHILD_CHARS, CHILD_OVERLAP)
    assert len(windows) > 3
    assert all(len(window) <= CHILD_CHARS for window in windows)
    for previous, window in zip(windows, windows[1:]):
        assert window.startswith("Revenue")  # cut after a separator, never mid-word
        first_sentence = window[: window.index(". ") + 1]
        assert first_sentence in previous[-(CHILD_OVERLAP + len(SENTENCE)) :]  # the overlap repeats the tail


def test_paragraph_breaks_are_preferred_and_long_words_hard_cut():
    assert chunking.split_text("a" * 900 + "\n\n" + "b" * 900, CHILD_CHARS, CHILD_OVERLAP) == ["a" * 900, "b" * 900]
    assert chunking.split_text("x" * 25, 10) == ["x" * 10, "x" * 10, "x" * 5]


def test_text_children_fit_and_start_with_the_context_header():
    [parent] = chunking.text_parents("report.pdf", ExtractedText(4, SENTENCE * 60, {"page": 4}))
    assert (parent.content_type, parent.locator) == ("text", {"page": 4})
    assert parent.text == HEADER + (SENTENCE * 60).strip()
    assert len(parent.children) > 1
    assert all(child.startswith(HEADER) and len(child) <= CHILD_CHARS + len(HEADER) for child in parent.children)


def test_an_oversized_unit_becomes_numbered_parts():
    parents = chunking.text_parents("report.pdf", ExtractedText(4, SENTENCE * 200, {"page": 4}))
    assert [parent.locator for parent in parents] == [{"page": 4, "part": n} for n in (1, 2, 3)]
    assert all(len(parent.text) <= PARENT_MAX_CHARS for parent in parents)


def test_blank_units_make_no_parents():
    assert chunking.text_parents("report.pdf", ExtractedText(4, " \n\x00 \t", {"page": 4})) == []


def test_table_children_repeat_the_header_and_never_split_rows():
    rows = [(f"Region {n}", "x" * 40) for n in range(80)]
    [parent] = chunking.table_parents("report.pdf", table(rows))
    head = "Table 2: Revenue by region\n| Region | Revenue |\n|---|---|"
    assert parent.text.startswith(HEADER + head)
    assert len(parent.children) > 1
    seen = []
    for child in parent.children:
        body = child.removeprefix(HEADER)
        assert body.startswith(head + "\n") and len(body) <= CHILD_CHARS
        seen += body.split("\n")[3:]
    assert seen == [f"| Region {n} | {'x' * 40} |" for n in range(80)]  # every row whole, once, in order


def test_an_oversized_table_becomes_parts_that_repeat_the_header():
    parents = chunking.table_parents("report.pdf", table([(f"Region {n}", "y" * 100) for n in range(100)]))
    assert [parent.locator for parent in parents] == [{"page": 4, "table": 1, "part": n} for n in (1, 2)]
    assert all(len(parent.text) <= PARENT_MAX_CHARS and "\n| Region | Revenue |\n" in parent.text for parent in parents)


def test_cells_stay_on_one_line_with_pipes_escaped():
    [parent] = chunking.table_parents("report.pdf", table([("A|B", "line\none")]))
    assert parent.text.endswith("| A\\|B | line one |")


def test_a_header_only_table_still_makes_one_parent():
    [parent] = chunking.table_parents("report.pdf", table([], lead_in=""))
    assert parent.text == HEADER + "| Region | Revenue |\n|---|---|"
    assert parent.children == [parent.text]


def test_a_figure_parent_is_the_summary_then_the_caption():
    parent = chunking.figure_parent("report.pdf", figure(), "Block diagram: Upload leads to Validate.")
    assert parent.content_type == "figure"
    assert parent.text == "report.pdf | page 3\nBlock diagram: Upload leads to Validate.\n\nCaption: Figure 3: Ingestion flow"
    assert parent.children == [parent.text]


def test_a_pending_figure_embeds_its_caption_or_a_fallback_never_an_empty_string():
    parent = chunking.figure_parent("report.pdf", figure(caption=" "), "")
    assert parent.text == "report.pdf | page 3\nCaption: figure on page 3 of report.pdf"
    assert parent.children == [parent.text]


def test_a_long_summary_is_cut_and_the_caption_kept():
    parent = chunking.figure_parent("report.pdf", figure(), "word " * 2000)
    assert len(parent.text) <= FIGURE_MAX_CHARS
    assert parent.text.endswith("\n\nCaption: Figure 3: Ingestion flow")
    assert all(len(child) <= CHILD_CHARS + len("report.pdf | page 3\n") for child in parent.children)
