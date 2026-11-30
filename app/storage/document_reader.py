"""Original files in local storage (dev): temp files, atomic moves and cleanup (PLAN.md §3.0, §3.8),
and public HTTPS downloads for the partner plugin.

The client filename never appears in a path: originals live at <upload_dir>/<source_id>/<file_hash><ext>.
"""

import hashlib
import ipaddress
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, unquote, urlsplit

import httpx

from app.config import Settings
from app.errors import AppError

StorageRef = dict[str, str]

FETCH_CHUNK = 1024 * 1024  # 1 MiB: the streaming unit and the MAX_UPLOAD_MB unit
FETCH_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
LOCAL_SUFFIXES = (".localhost", ".local", ".localdomain", ".internal")


def new_temp_path(upload_dir: Path) -> Path:
    """A fresh path under <upload_dir>/.tmp/, on the same volume as final storage."""
    tmp_dir = upload_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir / uuid.uuid4().hex


def store_upload(tmp: Path, upload_dir: Path, source_id: str, file_hash: str, suffix: str) -> tuple[StorageRef, bool]:
    """Move a validated temp file into storage atomically.

    Returns the storage_ref and whether this call created the file. Identical bytes already
    stored under the same name (for example the live version) are kept and the temp file dropped.
    """
    dest = upload_dir / source_id / f"{file_hash}{suffix}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    created = not dest.exists()
    if created:
        os.replace(tmp, dest)  # atomic on one volume
    else:
        tmp.unlink()
    return {"kind": "local", "path": dest.as_posix()}, created


def remove_file(storage_ref: StorageRef) -> None:
    Path(storage_ref["path"]).unlink(missing_ok=True)


def remove_other_files(upload_dir: Path, source_id: str, keep: StorageRef) -> None:
    """Delete every stored version of the source except `keep` (§3.8 B6). Callers hold the
    source's lock, so no upload can be arriving meanwhile."""
    kept = Path(keep["path"]).resolve()
    for path in (upload_dir / source_id).glob("*"):  # nothing when the folder is gone
        if path.resolve() != kept:
            path.unlink()


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def remove_source_files(upload_dir: Path, source_id: str) -> None:
    """Delete <upload_dir>/<source_id>/ with every stored version (§3.8 D3)."""
    source_dir = upload_dir / source_id
    if source_dir.exists():
        shutil.rmtree(source_dir)


def fetch_to_path(storage_ref: StorageRef, upload_dir: Path) -> Path:
    """Local path of a stored original. Only the local branch exists until S3 storage is added."""
    if storage_ref.get("kind") != "local":
        raise ValueError(f"Unsupported storage kind: {storage_ref.get('kind')!r}")
    path = Path(storage_ref["path"]).resolve()
    if not path.is_relative_to(upload_dir.resolve()):
        raise ValueError("storage_ref points outside the upload directory")
    if not path.is_file():
        raise FileNotFoundError(f"Stored original is missing: {storage_ref['path']}")
    return path


def fetch_public_url(url: str, upload_dir: Path, settings: Settings, *, http_client: Any = None) -> tuple[Path, str]:
    """Download a public HTTPS object (S3) to a temp file under <upload_dir>/.tmp/; returns it with
    the file name from the URL path. SSRF guard: https only, no credentials, no IP literal or
    local host name, the host on S3_ALLOWED_HOSTS (empty refuses every URL), redirects never
    followed, explicit timeouts. MAX_UPLOAD_MB is checked on HEAD and enforced while streaming;
    the temp file is removed on any error.

    ponytail: host names are checked, not resolved, so the allowlist is the boundary; resolve and
    pin the address if an allowed domain could ever point inside the network.
    """
    parts = urlsplit(url)
    _check_url(parts, settings.s3_allowed_hosts)
    filename = re.split(r"[\\/]", unquote(parts.path))[-1].strip()
    if not filename:
        raise _refused("The URL path must end with a file name.")
    client = httpx.Client() if http_client is None else http_client
    path = new_temp_path(upload_dir)
    try:
        _download(client, url, path, settings.max_upload_mb * FETCH_CHUNK)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        if http_client is None:
            client.close()
    return path, filename


def _check_url(parts: SplitResult, allowed_hosts: str) -> None:
    allowed = [name.strip().strip(".").lower() for name in allowed_hosts.split(",") if name.strip().strip(".")]
    host = parts.hostname or ""
    if not allowed:
        raise _refused("S3_ALLOWED_HOSTS is empty: public URL fetches are disabled.")
    if parts.scheme != "https":
        raise _refused("Only https URLs are accepted.")
    if "@" in parts.netloc:
        raise _refused("URLs with credentials are refused.")
    if _is_ip(host) or host == "localhost" or host.endswith(LOCAL_SUFFIXES) or "." not in host:
        raise _refused("IP addresses and local host names are refused.")
    if not any(host == name or host.endswith(f".{name}") for name in allowed):
        raise _refused(f"The host {host} is not on S3_ALLOWED_HOSTS.")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _download(client: Any, url: str, path: Path, max_bytes: int) -> None:
    """HEAD when the server answers it, then a streamed GET into `path`. Transport errors and 5xx
    answers are transient (502); every other refusal is permanent (4xx)."""
    size = 0
    try:
        head = client.head(url, follow_redirects=False, timeout=FETCH_TIMEOUT)
        _check_redirect(head)
        if head.is_success:  # anything else: HEAD unsupported (or a GET-only signed URL); GET decides
            _check_length(head, max_bytes)
        with client.stream("GET", url, follow_redirects=False, timeout=FETCH_TIMEOUT) as response:
            _check_redirect(response)
            if response.status_code >= 500:
                raise AppError(502, "fetch_failed", f"The file server answered HTTP {response.status_code}; retry later.")
            if not response.is_success:
                raise AppError(400, "file_unavailable", f"The file URL answered HTTP {response.status_code}.")
            _check_length(response, max_bytes)
            with path.open("xb") as out:
                for chunk in response.iter_bytes(FETCH_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise _too_large(max_bytes)
                    out.write(chunk)
    except httpx.HTTPError as exc:
        raise AppError(502, "fetch_failed", "The file could not be downloaded; retry later.") from exc
    if size == 0:
        raise _empty()


def _check_redirect(response: httpx.Response) -> None:
    if 300 <= response.status_code < 400:
        raise _refused("The URL redirects; redirects are not followed.")


def _check_length(response: httpx.Response, max_bytes: int) -> None:
    length = response.headers.get("content-length", "")
    if not length.isdigit():
        return
    if int(length) == 0:
        raise _empty()
    if int(length) > max_bytes:
        raise _too_large(max_bytes)


def _refused(message: str) -> AppError:
    return AppError(400, "url_not_allowed", message)


def _too_large(max_bytes: int) -> AppError:
    return AppError(413, "file_too_large", f"The file exceeds the {max_bytes // FETCH_CHUNK} MB upload limit.")


def _empty() -> AppError:
    return AppError(400, "empty_file", "The file at the URL is empty.")
