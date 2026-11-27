# Ported verbatim from github.com/tamaracariappa/RAG-Multimodal-Pipeline, commit
# a864700de68bfa2e5ec102dcfcb6ff7149681cfa, multimodal_rag/figures.py (git blob
# 9488f0e8dc70ecfee2f3e5bee38afdd1691c2e49). Only this comment was added (PLAN.md section 5.4).
"""Which images and drawings on a PDF page are figures worth indexing.

CPU only - PyMuPDF and numpy, no OpenCV, no model, no API call. A candidate
that is not kept is reported as a ``Skip`` naming the reason, so nothing is
dropped silently: ``partition_document`` collects them and ``IngestReport``
counts them.

Raster images, in order: the same pixels on REPEAT_PAGES or more pages are a
logo, a header or an overlay; the same image twice on one page is indexed
once; then size and shape gates; then the blank check (flat pixels and a flat
soft mask); then a min-pooled grayscale thumbnail, soft mask composited over
white, is checked for ink, for edges and for QR-code finder patterns.

Vector drawings are clustered in two stages. Page borders and header or
footer rules are set aside first. ``Page.cluster_drawings`` then joins paths
that touch; clusters that sit on a table or an image, trace text, are a QR
code or are a lone decoration are dropped; the rest are joined across gaps of
up to MAX_GAP points unless a paragraph sits between them, which turns a
flowchart drawn as separate boxes into one figure. Each result takes in its
short label lines, is rendered, checked for ink and hashed, and the same
drawing on REPEAT_PAGES pages is dropped like a repeated image.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from typing import Any, Iterable, NamedTuple, Sequence

import numpy as np
import pymupdf

REPEAT_PAGES = 3  # the same pixels on this many pages are boilerplate
MIN_PIXELS = 32  # shorter side of the image itself
MIN_SIDE_PT = 20  # shorter side as drawn on the page
MIN_AREA_PT = 40 * 40
MAX_ASPECT = 20  # BCS703's equation strips run to 13.4
THUMB_PX = 256  # long edge of the thumbnail the content checks read
INK_LEVEL = 160  # gray below this is ink
MIN_INK = 0.005  # share of the thumbnail that has to be ink
MIN_EDGE = 1.0  # mean gray step between neighbouring pixels
BORDER = 0.9  # a path this share of the page wide and tall frames the page
RULE_PT = 1.5  # a path at most this thick is a rule; one this thin ...
RULE_WIDTH = 0.5  # ... at least this share of the page wide ...
RULE_BAND = 0.08  # ... in the top or bottom band is a header or footer line
DENSE_PATHS = 5000  # above this many paths, tiny ones are thinned first
TINY_PT = 2
GRID_PT = 4
TOLERANCE = 3  # stage 1: paths this close are one cluster
MAX_GAP = 24  # stage 2: clusters this close are one figure ...
PROSE_WORDS = 12  # ... unless a block of this many words sits between them
GLYPH_SHARE = 0.9  # this share of paths inside word boxes is outlined text
FILL_PATHS = 20  # fewer fill-only paths, with no word near, are decoration
LABEL_PT = 12  # words this close to a drawing belong to it
LABEL_WORDS = 8  # a label line has at most this many words
MARGIN_PT = 4
MIN_WIDTH, MIN_HEIGHT, MIN_PATHS = 40, 30, 3

#: Every threshold above, for the ingestion fingerprint: changing one
#: re-extracts every PDF.
SETTINGS = {name: value for name, value in globals().items() if name.isupper()}


class Skip(NamedTuple):
    """A figure candidate that was not indexed, and why."""

    page: int
    kind: str  # "raster" or "vector"
    reason: str
    bbox: tuple[float, ...]


# --------------------------------------------------------------------------
# Raster images
# --------------------------------------------------------------------------


def _digest(info: dict[str, Any]) -> str:
    return info.get("digest", b"").hex()


def repeated_hashes(pages: Iterable[Sequence[dict[str, Any]]]) -> set[str]:
    """Hashes of the images placed on REPEAT_PAGES or more pages.

    ``pages`` holds each page's ``get_image_info(xrefs=True)``.
    """
    counts = Counter(h for infos in pages for h in {_digest(i) for i in infos} if h)
    return {h for h, pages_with in counts.items() if pages_with >= REPEAT_PAGES}


def raster_figures(
    page: Any, infos: Sequence[dict[str, Any]], repeated: set[str], skipped: list[Skip]
) -> list[dict[str, Any]]:
    """The images on one page worth indexing, as ``xref``/``bbox``/``image_hash``.

    ``infos`` is the page's ``get_image_info(xrefs=True)``; every placement
    not returned is appended to ``skipped``.
    """
    records: list[dict[str, Any]] = []
    seen: set[tuple[Any, str]] = set()
    for info in infos:
        key = (info.get("xref"), _digest(info))
        reason = (
            "boilerplate_repeated"
            if key[1] in repeated
            else "duplicate"
            if key in seen
            else _raster_reason(page.parent, info)
        )
        seen.add(key)
        if reason:
            skipped.append(Skip(page.number + 1, "raster", reason, tuple(info["bbox"])))
        else:
            records.append({"xref": key[0], "bbox": list(info["bbox"]), "image_hash": key[1]})
    return records


def _raster_reason(document: Any, info: dict[str, Any]) -> str | None:
    x0, y0, x1, y1 = info["bbox"]
    width, height = abs(x1 - x0), abs(y1 - y0)
    if max(width, height) > MAX_ASPECT * min(width, height):
        return "extreme_aspect"
    if (
        min(info["width"], info["height"]) < MIN_PIXELS
        or min(width, height) < MIN_SIDE_PT
        or width * height < MIN_AREA_PT
    ):
        return "too_small"
    try:
        base, mask = _decode(document, info["xref"])
        return "blank" if _is_blank(base, mask) else _content_reason(_gray(base, mask))
    except Exception:  # a hard /Mask, an inline or undecodable image: kept, as before
        return None


def _decode(document: Any, xref: int) -> tuple[Any, Any]:
    """An image's base pixmap and its soft mask's, or None for no mask.

    ``Pixmap(document, xref)`` leaves the /SMask out, so it is read on its
    own. A hard /Mask raises: those images are kept unexamined.
    """
    if document.xref_get_key(xref, "Mask")[0] != "null":
        raise ValueError("hard /Mask")
    kind, smask = document.xref_get_key(xref, "SMask")
    mask = None if kind == "null" else pymupdf.Pixmap(document, int(smask.split()[0]))
    return pymupdf.Pixmap(document, xref), mask


def _is_blank(base: Any, mask: Any) -> bool:
    """True when an image and its soft mask are each a single flat value.

    Such an image is a spacer or an overlay: BCS703 places a black, fully
    transparent 1009x166 one on every page. Black ink whose shape lives only
    in the soft mask is a real figure, which is why the mask is checked too.
    """
    for pixmap in (base, mask):
        if pixmap is not None:
            values = np.frombuffer(pixmap.samples, np.uint8).reshape(-1, pixmap.n)
            if (values != values[0]).any():
                return False
    return True


def _channel(pixmap: Any) -> np.ndarray:
    if pixmap.alpha:
        pixmap = pymupdf.Pixmap(pixmap, 0)
    if pixmap.n != 1:
        pixmap = pymupdf.Pixmap(pymupdf.csGRAY, pixmap)
    return np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width)


def _gray(pixmap: Any, mask: Any = None) -> np.ndarray:
    """An 8-bit grayscale thumbnail, soft mask composited over white.

    Min-pooled down to THUMB_PX on the long edge rather than averaged, so a
    one-pixel line survives the shrink as ink.
    """
    gray = _channel(pixmap)
    if mask is not None:
        alpha = _channel(mask)
        rows = np.arange(gray.shape[0]) * alpha.shape[0] // gray.shape[0]
        cols = np.arange(gray.shape[1]) * alpha.shape[1] // gray.shape[1]
        alpha = alpha[np.ix_(rows, cols)] / 255.0
        gray = (255 - (255 - gray.astype(float)) * alpha).astype(np.uint8)
    k = -(-max(gray.shape) // THUMB_PX)
    if k > 1:
        h, w = (-(-side // k) * k for side in gray.shape)
        pad = ((0, h - gray.shape[0]), (0, w - gray.shape[1]))
        gray = np.pad(gray, pad, constant_values=255)
        gray = gray.reshape(h // k, k, w // k, k).min(axis=(1, 3))
    return gray


def _ink(gray: np.ndarray) -> float:
    return float((gray < INK_LEVEL).mean())


def _content_reason(gray: np.ndarray) -> str | None:
    """Why a thumbnail is not a figure, or None when it may be one."""
    if _ink(gray) < MIN_INK:
        return "near_blank"
    steps = gray.astype(np.int16)
    edges = np.abs(np.diff(steps, axis=0)).sum() + np.abs(np.diff(steps, axis=1)).sum()
    if edges / steps.size < MIN_EDGE:
        return "low_information"
    if _is_qr(gray < 128):
        return "qr_code"
    return None


_FINDER = np.array([1, 1, 3, 1, 1])


def _finders(line: np.ndarray) -> tuple[np.ndarray, dict[int, float]]:
    """Run starts, and the module size of each dark 1:1:3:1:1 window by first run."""
    starts = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    lengths = np.diff(np.r_[starts, line.size])
    if lengths.size < 5:
        return starts, {}
    windows = np.lib.stride_tricks.sliding_window_view(lengths, 5)
    unit = windows.sum(axis=1) / 7
    fits = (np.abs(windows - _FINDER * unit[:, None]) < _FINDER * unit[:, None] / 2).all(axis=1)
    hits = np.flatnonzero(fits & line[starts[:-4]] & (unit >= 1))
    return starts, dict(zip(hits.tolist(), unit[hits].tolist()))


def _is_qr(dark: np.ndarray) -> bool:
    """True when QR finder patterns mark three corners.

    A finder reads 1:1:3:1:1 both across and down, with the same module size
    both ways - a box with a word in it can match one direction, not both.
    """
    height, width = dark.shape
    corners: set[tuple[bool, bool]] = set()
    for y, row in enumerate(dark):
        starts, hits = _finders(row)
        for i, unit in hits.items():
            x = starts[i + 2] + (starts[i + 3] - starts[i + 2]) // 2
            corner = (2 * y >= height, 2 * x >= width)
            if corner == (True, True) or corner in corners:
                continue
            column_starts, column_hits = _finders(dark[:, x])
            down = column_hits.get(int(np.searchsorted(column_starts, y, side="right")) - 3)
            if down and abs(down - unit) <= unit / 3:
                corners.add(corner)
    return len(corners) == 3


# --------------------------------------------------------------------------
# Vector drawings
# --------------------------------------------------------------------------


def _gap(a: Sequence[float], b: Sequence[float]) -> float:
    """Distance between two rectangles along the axis that separates them most."""
    return max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3], 0.0)


def _overlap(rect: Any, box: Sequence[float]) -> float:
    """Share of ``rect`` covered by ``box``."""
    x0, y0 = max(rect.x0, box[0]), max(rect.y0, box[1])
    x1, y1 = min(rect.x1, box[2]), min(rect.y1, box[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) / max(rect.width * rect.height, 1.0)


def _between(a: Any, b: Any, block: Any) -> bool:
    """True when ``block`` sits in the gap between rectangles ``a`` and ``b``."""
    gap = pymupdf.Rect(
        min(a.x1, b.x1), min(a.y1, b.y1), max(a.x0, b.x0), max(a.y0, b.y0)
    ).normalize()
    return block.x0 < gap.x1 and block.x1 > gap.x0 and block.y0 < gap.y1 and block.y1 > gap.y0


def _thin(paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold tiny paths into one stand-in per GRID_PT cell, keeping their count.

    cluster_drawings compares paths pairwise, so a scatter plot of thousands
    of markers stalls it; one stand-in per cell clusters the same way, and
    ``count`` keeps the too_few_paths check honest.
    """
    kept, cells = [], {}
    for path in paths:
        rect = path["rect"]
        if rect.width >= TINY_PT or rect.height >= TINY_PT:
            kept.append(path)
            continue
        cell = cells.setdefault((rect.x0 // GRID_PT, rect.y0 // GRID_PT), {**path, "count": 0})
        cell["rect"] = cell["rect"] | rect
        cell["count"] += 1
    return kept + list(cells.values())


class _Words:
    """A page's words, read once and only when a cluster needs them."""

    def __init__(self, page: Any) -> None:
        words = page.get_text("words")
        self.boxes = np.array([w[:4] for w in words], float).reshape(-1, 4)
        lines: dict[tuple[int, int], list[Any]] = defaultdict(lambda: [pymupdf.Rect(), 0])
        blocks: dict[int, list[Any]] = defaultdict(lambda: [pymupdf.Rect(), 0])
        for x0, y0, x1, y1, _, block, line, _ in words:
            for entry in (lines[block, line], blocks[block]):
                entry[0] |= pymupdf.Rect(x0, y0, x1, y1)
                entry[1] += 1
        self.prose = [rect for rect, count in blocks.values() if count >= PROSE_WORDS]
        self.labels = [
            rect
            for (block, _), (rect, count) in lines.items()
            if count <= LABEL_WORDS and blocks[block][1] < PROSE_WORDS
        ]

    def near(self, rect: Any, distance: float) -> bool:
        b = self.boxes
        gaps = np.maximum.reduce(
            [b[:, 0] - rect.x1, rect.x0 - b[:, 2], b[:, 1] - rect.y1, rect.y0 - b[:, 3]]
        )
        return bool((gaps <= distance).any())

    def holding(self, boxes: np.ndarray) -> np.ndarray:
        """Which of ``boxes`` lie inside a word box, give or take a point."""
        b = self.boxes[None]
        p = boxes[:, None]
        inside = (
            (p[..., 0] >= b[..., 0] - 1)
            & (p[..., 1] >= b[..., 1] - 1)
            & (p[..., 2] <= b[..., 2] + 1)
            & (p[..., 3] <= b[..., 3] + 1)
        )
        return inside.any(axis=1)


def _is_vector_qr(page: Any, rect: Any) -> bool:
    if max(rect.width, rect.height) > 1.25 * min(rect.width, rect.height):
        return False
    clip = rect + (-2, -2, 2, 2)
    zoom = THUMB_PX / max(clip.width, clip.height)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
    return _is_qr(_gray(pixmap) < 128)


class _Cluster(NamedTuple):
    rect: Any
    paths: list[dict[str, Any]]

    @property
    def count(self) -> int:
        return sum(path["count"] for path in self.paths)


def _stage_one(page: Any, paths: list[dict[str, Any]]) -> list[_Cluster]:
    rects = page.cluster_drawings(
        drawings=paths, x_tolerance=TOLERANCE, y_tolerance=TOLERANCE, final_filter=False
    )
    boxes = np.array([tuple(path["rect"]) for path in paths])
    clusters = []
    for rect in rects:
        inside = (
            (boxes[:, 0] >= rect.x0 - 0.01)
            & (boxes[:, 1] >= rect.y0 - 0.01)
            & (boxes[:, 2] <= rect.x1 + 0.01)
            & (boxes[:, 3] <= rect.y1 + 0.01)
        )
        clusters.append(_Cluster(rect, [paths[i] for i in np.flatnonzero(inside)]))
    return clusters


def _junk(page: Any, cluster: _Cluster, excluded: Sequence[Any], words: _Words) -> str | None:
    """Why a stage-one cluster cannot be (part of) a figure, or None."""
    rect, count = cluster.rect, cluster.count
    if any(_overlap(rect, box) >= 0.5 for box in excluded):
        return "inside_table_or_image"
    boxes = np.array([tuple(path["rect"]) for path in cluster.paths])
    weights = np.array([path["count"] for path in cluster.paths])
    if len(words.boxes) and weights[words.holding(boxes)].sum() >= GLYPH_SHARE * count:
        return "text_glyphs"
    if min(rect.width, rect.height) >= MIN_SIDE_PT and count >= MIN_PATHS and _is_vector_qr(page, rect):
        return "qr_code"
    if (
        count < FILL_PATHS
        and all(path["type"] == "f" for path in cluster.paths)
        and not words.near(rect, LABEL_PT)
    ):
        return "decorative_fill"
    return None


def _lettering(cluster: _Cluster, words: _Words) -> bool:
    """Outlined lettering: fill-only shapes sharing one top and one baseline.

    A title set in outlines has no text layer for text_glyphs to find, and a
    byline near it makes it look labelled. Bars differ in height and filled
    boxes hold their labels, so neither matches.

    ponytail: one line of capitals only; mixed-case outlines (ascenders,
    descenders) still pass as a figure. Compare glyph rows if they show up.
    """
    rects = [path["rect"] for path in cluster.paths]
    return (
        len(rects) >= MIN_PATHS
        and all(path["type"] == "f" for path in cluster.paths)
        and max(r.y0 for r in rects) - min(r.y0 for r in rects) <= RULE_PT
        and max(r.y1 for r in rects) - min(r.y1 for r in rects) <= RULE_PT
        and not words.near(cluster.rect, 0)
    )


def _stage_two(clusters: list[_Cluster], prose: Sequence[Any]) -> list[_Cluster]:
    """Join clusters within MAX_GAP of each other unless prose sits between."""
    parent = list(range(len(clusters)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(clusters):
        for j in range(i + 1, len(clusters)):
            b = clusters[j]
            if _gap(a.rect, b.rect) <= MAX_GAP and not any(
                _between(a.rect, b.rect, block) for block in prose
            ):
                parent[root(i)] = root(j)
    groups: dict[int, list[_Cluster]] = defaultdict(list)
    for i, cluster in enumerate(clusters):
        groups[root(i)].append(cluster)
    merged = []
    for group in groups.values():
        rect = pymupdf.Rect(group[0].rect)
        for cluster in group[1:]:
            rect |= cluster.rect
        merged.append(_Cluster(rect, [path for cluster in group for path in cluster.paths]))
    return sorted(merged, key=lambda c: (round(c.rect.y0, 2), round(c.rect.x0, 2)))


def vector_figures(
    page: Any, excluded: Sequence[Any], skipped: list[Skip], *, dpi: int
) -> list[dict[str, Any]]:
    """The vector drawings on one page worth indexing, rendered at ``dpi``.

    ``excluded`` are boxes a drawing must not mostly sit on: tables, whose
    rulings are drawings too, and placed images. Every candidate not returned
    is appended to ``skipped``.
    """
    number, area = page.number + 1, page.rect
    paths = []
    for path in page.get_cdrawings():
        rect = pymupdf.Rect(path["rect"]).normalize()
        if rect.width >= BORDER * area.width and rect.height >= BORDER * area.height:
            reason = "page_border"
        elif (
            rect.height <= RULE_PT
            and rect.width >= RULE_WIDTH * area.width
            and (
                rect.y1 <= area.y0 + RULE_BAND * area.height
                or rect.y0 >= area.y1 - RULE_BAND * area.height
            )
        ):
            reason = "header_footer_rule"
        else:
            paths.append({"rect": rect, "type": path.get("type", ""), "count": 1})
            continue
        skipped.append(Skip(number, "vector", reason, tuple(rect)))
    if not paths:
        return []
    if len(paths) > DENSE_PATHS:
        paths = _thin(paths)

    words = None
    kept = []
    for cluster in _stage_one(page, paths):
        words = words or _Words(page)
        reason = _junk(page, cluster, excluded, words)
        if reason:
            skipped.append(Skip(number, "vector", reason, tuple(cluster.rect)))
        else:
            kept.append(cluster)
    if not kept:
        return []

    records = []
    for index, cluster in enumerate(_stage_two(kept, words.prose)):
        rect, count = cluster.rect, cluster.count
        if rect.width < MIN_WIDTH or rect.height < MIN_HEIGHT:
            reason = "too_small"
        elif count < MIN_PATHS:
            reason = "too_few_paths"
        elif all(min(p["rect"].width, p["rect"].height) <= RULE_PT for p in cluster.paths):
            reason = "rules_only"
        elif _lettering(cluster, words):
            reason = "text_glyphs"
        else:
            bbox = pymupdf.Rect(rect)
            for line in words.labels:
                if _gap(line, rect) <= LABEL_PT:
                    bbox |= line
            bbox = (bbox + (-MARGIN_PT, -MARGIN_PT, MARGIN_PT, MARGIN_PT)) & area
            pixmap = page.get_pixmap(dpi=dpi, clip=bbox, alpha=False)
            reason = "near_blank" if _ink(_gray(pixmap)) < MIN_INK else None
        if reason:
            skipped.append(Skip(number, "vector", reason, tuple(rect)))
            continue
        records.append(
            {
                "extraction_method": "vector_drawing",
                "bbox": list(bbox),
                "cluster_index": index,
                "drawing_count": count,
                "render_dpi": dpi,
                "image_hash": sha256(pixmap.tobytes("png")).hexdigest(),
            }
        )
    return records


def drop_repeated(records: list[dict[str, Any]], skipped: list[Skip]) -> list[dict[str, Any]]:
    """Drop vector drawings rendered identically on REPEAT_PAGES or more pages.

    Repeated raster images are caught up front by their digest; a drawing's
    hash only exists once it is rendered, so this runs after every page.
    """
    vector = {
        (r["image_hash"], r["page_number"])
        for r in records
        if r.get("extraction_method") == "vector_drawing"
    }
    counts = Counter(image_hash for image_hash, _ in vector)
    kept = []
    for record in records:
        if record.get("extraction_method") == "vector_drawing" and counts[record["image_hash"]] >= REPEAT_PAGES:
            skipped.append(
                Skip(record["page_number"], "vector", "boilerplate_repeated", tuple(record["bbox"]))
            )
        else:
            kept.append(record)
    return kept
