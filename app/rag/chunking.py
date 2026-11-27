"""Parent-child chunking (PLAN.md §5.3). Parents are what the answer model reads and cites; children
are the embedding units, each a window of its parent. Both start with a context header line such
as `report.pdf | page 7`, so no embedding input is ever empty.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only: the extractors import CAPTION_CHARS from this module
    from app.extractors.base import ExtractedTable, ExtractedText, FigureCandidate

# Fingerprinted (Appendix B): changing one re-ingests every document.
CHILD_CHARS = 1500  # ≈ 375 tokens: the embedding unit
CHILD_OVERLAP = 200  # prose only, cut on whitespace
PARENT_MAX_CHARS = 6000  # ≈ 1,500 tokens: the unit the answer model reads and cites
FIGURE_MAX_CHARS = 4000  # figure parents (§3.0)
CAPTION_CHARS = 400  # text the extractors take before/after a figure and before a table
HEADER_MAX_CHARS = 200
SEPARATORS = ("\n\n", "\n", ". ", " ")  # coarsest first; a hard cut is the last resort

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # control characters other than \t and \n
_SPACES = re.compile(r"[^\S\n]+")  # whitespace runs other than line breaks


@dataclass(frozen=True)
class Parent:
    content_type: str  # text | table | figure
    locator: dict
    text: str  # header line + body
    children: list[str]  # embedding inputs: header line + one window of the body


def clean(text: str) -> str:
    """Control characters stripped and spaces squashed; line breaks kept, blank runs collapsed."""
    lines = (_SPACES.sub(" ", line).strip() for line in _CONTROL.sub(" ", text).split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def locator_label(locator: dict) -> str:
    """How a citation names the unit: `page 7`, or `image` for a standalone image."""
    return "image" if locator.get("image") else f"page {locator['page']}"


def header(filename: str, locator: dict, heading_path: tuple[str, ...] = ()) -> str:
    parts = (filename, locator_label(locator), " > ".join(heading_path))
    return " | ".join(part for part in parts if part)[:HEADER_MAX_CHARS]


def split_text(text: str, size: int, overlap: int = 0) -> list[str]:
    """Windows of at most `size` chars cut at the coarsest separator that fits. Each window starts
    with up to `overlap` chars of whole pieces from the end of the previous one, so an overlap
    always begins after a separator, never mid-word."""
    windows: list[str] = []
    current: list[str] = []
    length = 0
    for piece in _pieces(text, size, SEPARATORS):
        if current and length + len(piece) > size:
            windows.append("".join(current))
            while current and (length > overlap or length + len(piece) > size):
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)
    windows.append("".join(current))  # _pieces always yields at least one piece
    return [window.strip() for window in windows if window.strip()]


def text_parents(filename: str, item: ExtractedText) -> list[Parent]:
    """One parent per unit; a unit past PARENT_MAX_CHARS becomes consecutive numbered parts."""
    line = header(filename, item.locator, item.heading_path)
    bodies = split_text(clean(item.text), PARENT_MAX_CHARS - len(line) - 1)
    return [
        _parent("text", _part(item.locator, number, len(bodies)), line, body, split_text(body, CHILD_CHARS, CHILD_OVERLAP))
        for number, body in enumerate(bodies, start=1)
    ]


def table_parents(filename: str, table: ExtractedTable) -> list[Parent]:
    """Markdown after the lead-in, first row as header. Rows are never split: every parent and
    child repeats the lead-in and the header row instead of overlapping."""
    line = header(filename, table.locator)
    head = "\n".join(filter(None, (clean(table.lead_in), _row(table.header), "|" + "---|" * len(table.header))))
    rows = [_row(row) for row in table.rows]
    batches = _batches(rows, len(line) + 1 + len(head), PARENT_MAX_CHARS)
    return [
        _parent(
            "table",
            _part(table.locator, number, len(batches)),
            line,
            "\n".join([head, *batch]),
            ["\n".join([head, *child]) for child in _batches(batch, len(head), CHILD_CHARS)],
        )
        for number, batch in enumerate(batches, start=1)
    ]


def figure_parent(filename: str, figure: FigureCandidate, summary: str) -> Parent:
    """The vision summary (empty while pending or failed), then the caption, which is kept whole
    and is never empty: a figure is always findable."""
    line = header(filename, figure.locator)
    caption = "Caption: " + (clean(figure.caption) or f"figure on {locator_label(figure.locator)} of {filename}")
    room = FIGURE_MAX_CHARS - len(line) - 1 - len(caption) - 2
    body = "\n\n".join(filter(None, (clean(summary)[: max(room, 0)].strip(), caption)))
    return _parent("figure", figure.locator, line, body, split_text(body, CHILD_CHARS, CHILD_OVERLAP))


def _pieces(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    """`text` cut into pieces of at most `size` chars that join back to it exactly."""
    if len(text) <= size:
        return [text]
    for index, separator in enumerate(separators):
        if separator in text:
            parts = text.split(separator)
            pieces = []
            for part in [part + separator for part in parts[:-1]] + parts[-1:]:
                pieces += _pieces(part, size, separators[index + 1 :])
            return [piece for piece in pieces if piece]
    return [text[start : start + size] for start in range(0, len(text), size)]


def _batches(rows: list[str], fixed: int, limit: int) -> list[list[str]]:
    """Consecutive whole rows, at least one per batch, while `fixed` plus the rows (one line each)
    stays within `limit`. A table without data rows still gives one (empty) batch."""
    batches: list[list[str]] = [[]]
    size = fixed
    for row in rows:
        if batches[-1] and size + len(row) + 1 > limit:
            batches.append([])
            size = fixed
        batches[-1].append(row)
        size += len(row) + 1
    return batches


def _row(cells: list[str]) -> str:
    """One Markdown row: each cell on one line, `|` escaped."""
    return "| " + " | ".join(" ".join(_CONTROL.sub(" ", cell).split()).replace("|", "\\|") for cell in cells) + " |"


def _part(locator: dict, number: int, total: int) -> dict:
    return locator | {"part": number} if total > 1 else locator


def _parent(content_type: str, locator: dict, line: str, body: str, windows: list[str]) -> Parent:
    return Parent(content_type, locator, f"{line}\n{body}", [f"{line}\n{window}" for window in windows])
