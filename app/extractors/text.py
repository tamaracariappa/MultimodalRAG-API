"""Plain text (.txt) and CSV (.csv), standard library only.

Both are decoded as UTF-8 (a BOM dropped) or, when that fails, as Latin-1, and read up to a cap,
so a 50 MB upload never sits in memory whole. A .txt file is one text unit; a .csv file is one
table whose header comes back in every chunk (app/rag/partner_pipeline.py cuts the chunks).
"""

import csv
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import TextIO, TypeVar

from app.config import Settings
from app.errors import AppError
from app.extractors.base import ExtractedTable, ExtractedText, Extraction
from app.rag import chunking

MAX_TEXT_CHARS = 2_000_000  # about 1,000 chunks; the embeddings of many more would crowd 512 MiB
MARKDOWN_MAX_COLUMNS = 8  # a wider CSV is written as `Column: value` records

T = TypeVar("T")


def extract_txt(path: Path, filename: str, settings: Settings) -> Extraction:
    """The text as one unit located {"section": 1}: line endings unified, control characters and
    space runs squashed, blank runs collapsed. Text past MAX_TEXT_CHARS is not read and a warning
    says so. Blank text gives no unit, so the job ends as empty_extraction."""
    text = _decoded(path, lambda file: file.read(MAX_TEXT_CHARS + 1))
    warnings = []
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
        warnings.append(f"Only the first {MAX_TEXT_CHARS:,} characters of {filename} were indexed.")
    text = chunking.clean(text)
    return Extraction(1, [ExtractedText(1, text, {"section": 1})] if text else [], [], [], [], warnings)


def extract_csv(path: Path, filename: str, settings: Settings) -> Extraction:
    """One table located {"table": 1}, rows streamed: empty rows skipped, cells stripped, at most
    MAX_CSV_ROWS data rows kept (a warning says when more were left). The first row is the header
    unless a cell in it is a number; unnamed columns, and columns only some rows reach, are named
    `Column n`. Past MARKDOWN_MAX_COLUMNS columns the rows become `Column: value` records."""
    limit = settings.max_csv_rows
    try:  # the header, `limit` data rows and one more, to know whether rows were left
        rows = _decoded(path, lambda file: list(islice(_non_empty(csv.reader(file)), limit + 2)), newline="")
    except csv.Error as exc:  # e.g. a field past the csv module's 128 KiB limit
        raise AppError(400, "corrupt_file", "The CSV file cannot be parsed.") from exc
    if not rows:
        return Extraction(1, [], [], [], [], [])
    header = [] if any(_is_number(cell) for cell in rows[0]) else rows[0]
    data = rows[1:] if header else rows
    warnings = []
    if len(data) > limit:
        data = data[:limit]
        warnings.append(f"Only the first {limit:,} rows of {filename} were indexed (MAX_CSV_ROWS).")
    width = max(map(len, [header, *data]))
    header = [name or f"Column {number}" for number, name in enumerate(header + [""] * (width - len(header)), start=1)]
    data = [row + [""] * (width - len(row)) for row in data]
    table = ExtractedTable(1, header, data, filename, {"table": 1}, records=width > MARKDOWN_MAX_COLUMNS)
    return Extraction(1, [], [table], [], [], warnings)


def _decoded(path: Path, read: Callable[[TextIO], T], newline: str | None = None) -> T:
    """`read` over the file as UTF-8 (a BOM dropped), or over it again as Latin-1 when that fails."""
    try:
        with path.open(encoding="utf-8-sig", newline=newline) as file:
            return read(file)
    except UnicodeDecodeError:
        with path.open(encoding="latin-1", newline=newline) as file:
            return read(file)


def _non_empty(rows: Iterable[list[str]]) -> Iterator[list[str]]:
    """Rows with their cells stripped, rows without any text left out."""
    for row in rows:
        cells = [cell.strip() for cell in row]
        if any(cells):
            yield cells


def _is_number(cell: str) -> bool:
    try:
        float(cell.replace(",", ""))
    except ValueError:
        return False
    return True
