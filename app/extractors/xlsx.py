"""Excel (.xlsx) with openpyxl: one unit per worksheet.

The workbook is opened read-only with cached values (formulas give their last computed result);
defusedxml, installed, hardens openpyxl's XML parsing. A non-empty sheet becomes one table:
empty rows and trailing empty columns dropped, the first remaining row as header. Pictures
under xl/media/ go through the shared Office media rules (app/extractors/ooxml.py) and follow
the last sheet.
"""

import zipfile
from pathlib import Path
from typing import Any

import openpyxl

from app.config import Settings
from app.extractors import ooxml
from app.extractors.base import ExtractedTable, Extraction

render_figure = ooxml.render_figure


def extract(path: Path, filename: str, settings: Settings) -> Extraction:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = workbook.worksheets
        tables = []
        for unit, sheet in enumerate(sheets, start=1):
            rows = _rows(sheet)
            if rows:
                tables.append(ExtractedTable(unit, rows[0], rows[1:], f"Sheet: {sheet.title}", {"sheet": sheet.title}))
    finally:
        workbook.close()
    units = len(sheets)
    with zipfile.ZipFile(path) as archive:
        media = sorted(name for name in archive.namelist() if name.startswith("xl/media/") and not name.endswith("/"))
        placements = [
            ooxml.Placement(max(units, 1), name, archive.read(name), {"image": number}, f"picture {number} in {filename}")
            for number, name in enumerate(media, start=1)
        ]
    figures, skips = ooxml.media_figures(placements)
    return Extraction(units, [], tables, figures, skips, [])


def _rows(sheet: Any) -> list[list[str]]:
    """Cell text row by row, without empty rows or trailing empty columns.

    ponytail: a sheet is held in memory whole; MAX_OOXML_UNCOMPRESSED_MB bounds it. Stream rows
    into table chunks if sheets of millions of cells ever arrive.
    """
    sheet.reset_dimensions()  # read every stored row, even when the file's <dimension> is wrong
    rows = [["" if value is None else str(value).strip() for value in row] for row in sheet.iter_rows(values_only=True)]
    rows = [row for row in rows if any(row)]
    width = max((max(index for index, cell in enumerate(row) if cell) + 1 for row in rows), default=0)
    return [row[:width] + [""] * (width - len(row)) for row in rows]
