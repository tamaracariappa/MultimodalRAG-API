"""Word (.docx) with python-docx: body paragraphs and tables in reading order.

Each heading (styles Title and Heading 1-9) starts a section: one text unit holding the section's
paragraphs, with its heading path. A table takes the paragraph before it as its lead-in.
Pictures in the body go through the shared Office media rules (app/extractors/ooxml.py), with
the text before and after them as caption; header and footer pictures (logos) are never read.
Content controls (w:sdt) are unwrapped.

ponytail: text inside text boxes and legacy VML pictures are not read; walk w:txbxContent and
v:imagedata if documents depending on them turn up.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.config import Settings
from app.extractors import ooxml
from app.extractors.base import ExtractedTable, ExtractedText, Extraction
from app.rag.chunking import CAPTION_CHARS

render_figure = ooxml.render_figure

LEAD_IN_CHARS = 200
HEADING = re.compile(r"Heading ([1-9])")


def extract(path: Path, filename: str, settings: Settings) -> Extraction:
    document = docx.Document(path)
    texts: list[ExtractedText] = []
    tables: list[ExtractedTable] = []
    pictures: list[list[Any]] = []  # [section, rId, text before, text after (None until seen)]
    section, headings, lines, filled = 1, [], [], False
    previous = ""  # the last non-empty paragraph: a table's lead-in, a picture's caption start
    for element in _blocks(document.element.body):
        if element.tag == qn("w:p"):
            paragraph = Paragraph(element, document)
            text = " ".join(paragraph.text.split())
            level = _heading_level(paragraph) if text else 0
            if level:
                if filled:  # the open section has content: close it, open the next
                    _close(texts, section, headings, lines)
                    section, lines, filled = section + 1, [], False
                headings = [*headings[: level - 1], text]
            elif text:
                lines.append(text)
                filled = True
            if text:
                for picture in pictures:
                    picture[3] = text if picture[3] is None else picture[3]
                previous = text
        else:  # w:tbl
            rows = [[" ".join(cell.text.split()) for cell in row.cells] for row in Table(element, document).rows]
            if any(any(row) for row in rows):
                locator = {"section": section, "table": len(tables) + 1}
                tables.append(ExtractedTable(section, rows[0], rows[1:], previous[-LEAD_IN_CHARS:], locator))
                filled = True
        for rid in element.xpath(".//a:blip/@r:embed"):
            pictures.append([section, rid, previous, None])
            filled = True
    _close(texts, section, headings, lines)

    related = document.part.related_parts
    placements = []
    for unit, rid, before, after in pictures:
        part = related.get(rid)
        if part is None:  # a broken relationship: nothing to read
            continue
        caption = " ".join(filter(None, (before[-CAPTION_CHARS:], (after or "")[:CAPTION_CHARS])))
        caption = caption or f"picture in section {unit} of {filename}"
        placements.append(ooxml.Placement(unit, part.partname.lstrip("/"), part.blob, {"section": unit}, caption))
    figures, skips = ooxml.media_figures(placements)
    return Extraction(section, texts, tables, figures, skips, [])


def _blocks(parent: Any) -> Iterator[Any]:
    """Body paragraphs and tables in reading order, content controls unwrapped."""
    for child in parent.iterchildren():
        if child.tag in (qn("w:p"), qn("w:tbl")):
            yield child
        elif child.tag == qn("w:sdt"):
            content = child.find(qn("w:sdtContent"))
            if content is not None:
                yield from _blocks(content)


def _heading_level(paragraph: Paragraph) -> int:
    style = paragraph.style
    name = (style.name or "") if style is not None else ""
    if name == "Title":
        return 1
    match = HEADING.fullmatch(name)
    return int(match[1]) if match else 0


def _close(texts: list[ExtractedText], section: int, headings: list[str], lines: list[str]) -> None:
    if lines:
        texts.append(ExtractedText(section, "\n\n".join(lines), {"section": section}, tuple(headings)))
