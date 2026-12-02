""".txt and .csv (app/extractors/text.py), each upload validated first and then extracted and cut
into chunks: decoding (UTF-8, BOM, Latin-1), whitespace, blank files, header-preserving table
chunks (Markdown up to 8 columns, `Column: value` records past that) and the character, row and
chunk caps. No OpenAI call is made."""

import io

import pytest

from app.errors import AppError
from app.extractors import text
from app.rag import partner_pipeline as pp
from app.rag.openai_client import AIClient
from app.rag.usage import UsageContext
from app.validation import uploads
from factories import make_settings
from fake_openai import FakeOpenAI


def ingest(tmp_path, name, content, **overrides):
    settings = make_settings(tmp_path / "uploads", **overrides)
    upload = uploads.validate_upload(name, io.BytesIO(content), settings)
    ai = AIClient(settings, FakeOpenAI())  # any OpenAI call would fail the test
    return pp.extract_partner_chunks(upload.path, upload.filename, upload.file_type, settings=settings, ai=ai, ctx=UsageContext())


def table_lines(result, title):
    """Every chunk is a table chunk starting with `title`; the lines after it, in order."""
    lines = []
    for chunk in result.chunks:
        assert chunk.content_type == "table" and chunk.chunk_data.startswith(title + "\n")
        lines += chunk.chunk_data.removeprefix(title + "\n").split("\n")
    return lines


# --- .txt ---


@pytest.mark.parametrize(
    "content",
    [
        "Café notes\r\n\r\n\r\nline  two\tend\r\n".encode(),
        b"\xef\xbb\xbf" + "Café notes\r\n\r\n\r\nline  two\tend\r\n".encode(),
        "Café notes\r\n\r\n\r\nline  two\tend\r\n".encode("latin-1"),
    ],
    ids=["utf-8", "utf-8-bom", "latin-1"],
)
def test_text_is_decoded_and_its_whitespace_normalised(tmp_path, content):
    result = ingest(tmp_path, "notes.txt", content)
    assert [(chunk.chunk_data, chunk.content_type, chunk.locator) for chunk in result.chunks] == [
        ("notes.txt | section 1\nCafé notes\n\nline two end", "text", {"section": 1})
    ]


def test_blank_text_gives_no_chunk(tmp_path):
    assert ingest(tmp_path, "blank.txt", b" \r\n\t\n\x0c\n").chunks == []


def test_text_past_the_character_cap_is_left_with_a_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(text, "MAX_TEXT_CHARS", 10)
    result = ingest(tmp_path, "long.txt", b"0123456789 and more")
    assert [chunk.chunk_data for chunk in result.chunks] == ["long.txt | section 1\n0123456789"]
    assert result.warnings == ["Only the first 10 characters of long.txt were indexed."]


# --- .csv ---


def test_a_narrow_csv_is_a_markdown_table_whose_header_repeats_in_every_chunk(tmp_path):
    rows = "".join(f"Region {n}, {n}.5 ,note {n}\r\n" for n in range(300))
    result = ingest(tmp_path, "sales.csv", f"Region,Revenue,Note\r\n\r\n,,\r\n{rows}".encode())
    head = "Table (table 1): sales.csv\n| Region | Revenue | Note |\n|---|---|---|\n"
    assert len(result.chunks) > 1
    seen = []
    for chunk in result.chunks:
        assert chunk.content_type == "table" and chunk.chunk_data.startswith(head)  # the header in every chunk
        seen += chunk.chunk_data.removeprefix(head).split("\n")
    assert seen == [f"| Region {n} | {n}.5 | note {n} |" for n in range(300)]  # empty rows skipped, cells stripped
    assert [chunk.chunk_number for chunk in result.chunks] == list(range(len(result.chunks)))


def test_a_wide_csv_writes_every_row_as_a_column_value_record(tmp_path):
    rows = [[f"r{n}c{k}" for k in range(1, 10)] for n in range(200)]
    rows[0][1] = ""  # an empty cell is left out of its record
    content = "\n".join([",".join(f"col{k}" for k in range(1, 10)), *(",".join(row) for row in rows)]).encode()
    result = ingest(tmp_path, "wide.csv", content)
    assert len(result.chunks) > 1
    assert table_lines(result, "Table (table 1): wide.csv") == [
        "col1: r0c1; col3: r0c3; col4: r0c4; col5: r0c5; col6: r0c6; col7: r0c7; col8: r0c8; col9: r0c9",
        *["; ".join(f"col{k}: r{n}c{k}" for k in range(1, 10)) for n in range(1, 200)],
    ]
    eight = ingest(tmp_path, "eight.csv", b"a,b,c,d,e,f,g,h\n1,2,3,4,5,6,7,8\n")  # up to 8 columns: Markdown
    assert table_lines(eight, "Table (table 1): eight.csv") == [
        "| a | b | c | d | e | f | g | h |",
        "|---|---|---|---|---|---|---|---|",
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |",
    ]


def test_without_a_header_row_columns_are_named_and_ragged_rows_padded(tmp_path):
    result = ingest(tmp_path, "data.csv", b"1,2\n3,4,5\n")
    assert table_lines(result, "Table (table 1): data.csv") == [
        "| Column 1 | Column 2 | Column 3 |",
        "|---|---|---|",
        "| 1 | 2 |  |",
        "| 3 | 4 | 5 |",
    ]


@pytest.mark.parametrize(
    "content",
    [b"\xef\xbb\xbfVille,Pays\nMontr\xc3\xa9al,Canada\n", "Ville,Pays\nMontréal,Canada\n".encode("latin-1")],
    ids=["utf-8-bom", "latin-1"],
)
def test_csv_decoding_drops_the_bom_and_falls_back_to_latin_1(tmp_path, content):
    result = ingest(tmp_path, "cities.csv", content)
    assert table_lines(result, "Table (table 1): cities.csv") == ["| Ville | Pays |", "|---|---|", "| Montréal | Canada |"]


@pytest.mark.parametrize(("rows", "warned"), [(3, False), (10, True)])
def test_rows_past_max_csv_rows_are_left_with_a_warning(tmp_path, rows, warned):
    content = b"n\n" + b"".join(b"%d\n" % i for i in range(rows))
    result = ingest(tmp_path, "big.csv", content, max_csv_rows=3)
    assert table_lines(result, "Table (table 1): big.csv") == ["| n |", "|---|", "| 0 |", "| 1 |", "| 2 |"]
    assert result.warnings == (["Only the first 3 rows of big.csv were indexed (MAX_CSV_ROWS)."] if warned else [])


def test_chunks_past_max_csv_chunks_are_left_with_a_warning(tmp_path):
    content = b"text,n\n" + b"".join(b"%s,%d\n" % (b"x" * 1000, n) for n in range(20))  # three rows per chunk
    result = ingest(tmp_path, "long.csv", content, max_csv_chunks=2)
    assert [chunk.chunk_number for chunk in result.chunks] == [0, 1]
    assert result.counts["chunks"] == 2 and result.counts["by_type"]["table"] == 2
    assert result.warnings == ["Only the first 2 chunks of long.csv were indexed (MAX_CSV_CHUNKS)."]


def test_a_csv_without_any_text_gives_no_chunk(tmp_path):
    assert ingest(tmp_path, "empty.csv", b"\n , \n\r\n,,\n").chunks == []


def test_a_csv_field_past_the_csv_module_limit_is_corrupt(tmp_path):
    with pytest.raises(AppError) as caught:
        ingest(tmp_path, "huge.csv", b"a\n" + b"x" * 200_000 + b"\n")
    assert (caught.value.status_code, caught.value.code) == (400, "corrupt_file")
