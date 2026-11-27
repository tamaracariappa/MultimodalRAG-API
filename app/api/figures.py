"""GET /api/v1/figures/{parent_id}: one figure of a live document version as WebP (PLAN.md §4.2).

Figures are re-rendered from the stored original on demand, after checking it still holds the
exact ingested bytes, and kept in a small in-memory LRU.
"""

import json
import threading
from collections import OrderedDict
from pathlib import Path as FilePath
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Path, Request, Response

from app.api.deps import SettingsDep, StoreDep, require_any_key
from app.errors import AppError
from app.extractors import RENDER
from app.extractors.base import encode_webp
from app.schemas import JOB_ID_PATTERN, ErrorResponse
from app.storage import document_reader

MAX_EDGE, QUALITY = 1600, 85
CACHE_CONTROL = "private, max-age=3600"

router = APIRouter(
    prefix="/api/v1",
    tags=["figures"],
    dependencies=[Depends(require_any_key())],
    responses={status: {"model": ErrorResponse} for status in (401, 403, 404, 422, 503)},
)

ParentId = Annotated[str, Path(pattern=JOB_ID_PATTERN)]  # a uuid4().hex, like job ids


class FigureCache:
    """Rendered figures, least recently used evicted first; shared by the route's threads."""

    def __init__(self, max_items: int) -> None:
        self._items: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._lock = threading.Lock()
        self._max_items = max_items

    def get(self, key: tuple[Any, ...]) -> bytes | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            return self._items.get(key)

    def put(self, key: tuple[Any, ...], image: bytes) -> None:
        with self._lock:
            self._items[key] = image
            self._items.move_to_end(key)
            if len(self._items) > self._max_items:
                self._items.popitem(last=False)


@router.get(
    "/figures/{parent_id}",
    response_class=Response,
    responses={200: {"content": {"image/webp": {}}, "description": "The figure as WebP."}, 304: {"description": "Not modified."}},
)
def get_figure(
    parent_id: ParentId,
    request: Request,
    store: StoreDep,
    settings: SettingsDep,
    if_none_match: Annotated[str | None, Header()] = None,
) -> Response:
    """The parent must be a figure of its source's live version (guard G); `If-None-Match` with
    the current ETag answers 304."""
    parent = store.active_figure(parent_id)
    if parent is None:
        raise AppError(404, "figure_not_found", f"Figure '{parent_id}' was not found or is no longer live.")
    etag = f'"{parent_id}-w{MAX_EDGE}q{QUALITY}"'
    headers = {"ETag": etag, "Cache-Control": CACHE_CONTROL}
    if if_none_match and etag in if_none_match:
        return Response(status_code=304, headers=headers)
    cache: FigureCache = request.app.state.figure_cache
    key = (parent["file_hash"], json.dumps(parent["figure_locator"], sort_keys=True), MAX_EDGE, QUALITY)
    image = cache.get(key)
    if image is None:
        image = _render(parent, settings.upload_dir)
        cache.put(key, image)
    return Response(image, media_type="image/webp", headers=headers)


def _render(parent: dict[str, Any], upload_dir: FilePath) -> bytes:
    try:
        path = document_reader.fetch_to_path(parent["storage_ref"], upload_dir)
        intact = document_reader.file_sha256(path) == parent["file_hash"]
    except (OSError, ValueError):  # missing, unreadable or outside the upload directory
        intact = False
    if not intact:
        raise AppError(404, "figure_unavailable", "The original document of this figure is no longer available.")
    return encode_webp(RENDER[parent["file_type"]](path, parent["figure_locator"]), MAX_EDGE, QUALITY)
