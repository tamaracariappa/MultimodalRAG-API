"""PowerPoint (.pptx) with python-pptx: one unit per slide.

Each slide gives one text unit (its title, the text of its other shapes and its speaker notes),
one table per table shape (lead-in: the slide title) and its pictures, group shapes included,
as figure candidates through the shared Office media rules (app/extractors/ooxml.py).
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pptx
from pptx.shapes.group import GroupShape
from pptx.shapes.picture import Picture

from app.config import Settings
from app.extractors import ooxml
from app.extractors.base import ExtractedTable, ExtractedText, Extraction
from app.rag.chunking import CAPTION_CHARS

render_figure = ooxml.render_figure


def extract(path: Path, filename: str, settings: Settings) -> Extraction:
    presentation = pptx.Presentation(path)
    texts: list[ExtractedText] = []
    tables: list[ExtractedTable] = []
    placements: list[ooxml.Placement] = []
    for number, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        title = _squash(title_shape.text_frame.text) if title_shape is not None else ""
        title_id = title_shape.shape_id if title_shape is not None else None
        locator = {"slide": number, "title": title}
        parts, pictures, table_number = [title], [], 0
        for shape in _shapes(slide.shapes):
            if isinstance(shape, Picture):
                pictures.append(shape)
            elif shape.has_table:
                rows = [[_squash(cell.text) for cell in row.cells] for row in shape.table.rows]
                if any(any(row) for row in rows):
                    table_number += 1
                    tables.append(ExtractedTable(number, rows[0], rows[1:], title, locator | {"table": table_number}))
            elif shape.has_text_frame and shape.shape_id != title_id:
                parts.append(shape.text_frame.text)
        notes = _notes(slide)
        if notes:
            parts.append(f"Speaker notes: {notes}")
        text = "\n\n".join(part.strip() for part in parts if part.strip())
        if text:
            texts.append(ExtractedText(number, text, locator))
        caption = _squash(text)[:CAPTION_CHARS] or f"picture on slide {number} of {filename}"
        for picture in pictures:
            rid = picture._element.blip_rId
            if rid is None:  # a linked picture: nothing embedded to read
                continue
            part = slide.part.related_part(rid)
            placements.append(ooxml.Placement(number, part.partname.lstrip("/"), part.blob, locator, caption))
    figures, skips = ooxml.media_figures(placements)
    return Extraction(len(presentation.slides), texts, tables, figures, skips, [])


def _shapes(shapes: Any) -> Iterator[Any]:
    """Every shape of a slide, the members of group shapes in place of the group."""
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _shapes(shape.shapes)
        else:
            yield shape


def _notes(slide: Any) -> str:
    frame = slide.notes_slide.notes_text_frame if slide.has_notes_slide else None
    return frame.text.strip() if frame is not None else ""


def _squash(text: str) -> str:
    return " ".join(text.split())
