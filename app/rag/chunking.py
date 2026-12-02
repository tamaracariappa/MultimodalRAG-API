"""Text helpers behind the flat partner chunks (app/rag/partner_pipeline.py): cleaning, the context
header line such as `report.pdf | page 7`, separator-aware windows and Markdown table rows.
"""

import re

CAPTION_CHARS = 400  # text the extractors take before/after a figure and before a table
HEADER_MAX_CHARS = 200
SEPARATORS = ("\n\n", "\n", ". ", " ")  # coarsest first; a hard cut is the last resort
LOCATOR_KEYS = ("page", "slide", "sheet", "section", "table")  # the first one present names the unit

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # control characters other than \t and \n
_SPACES = re.compile(r"[^\S\n]+")  # whitespace runs other than line breaks


def clean(text: str) -> str:
    """Control characters stripped and spaces squashed; line breaks kept, blank runs collapsed."""
    lines = (_SPACES.sub(" ", line).strip() for line in _CONTROL.sub(" ", text).split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def locator_label(locator: dict) -> str:
    """How a chunk names its unit: `page 7`, `slide 3`, `sheet Revenue`, `section 2`, `table 1`,
    `image 4` (an embedded picture) or `image` (a standalone image file)."""
    for key in LOCATOR_KEYS:
        if key in locator:
            return f"{key} {locator[key]}"
    image = locator.get("image", True)
    return "image" if image is True else f"image {image}"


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
    return "| " + " | ".join(_cell(cell).replace("|", "\\|") for cell in cells) + " |"


def _record(header: list[str], cells: list[str]) -> str:
    """One row as `Column: value` pairs on one line, empty cells left out: in a wide table every
    value stays next to its column name."""
    return "; ".join(f"{_cell(name)}: {_cell(cell)}" for name, cell in zip(header, cells) if _cell(cell))


def _cell(text: str) -> str:
    """A cell on one line: control characters and whitespace runs become single spaces."""
    return " ".join(_CONTROL.sub(" ", text).split())
