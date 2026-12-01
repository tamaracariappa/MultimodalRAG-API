"""Temp files and public HTTPS downloads (S3 objects, presigned or public).

Every file lives under <upload_dir>/.tmp/<uuid> for one ingest only; the client file name never
appears in a path.
"""

import ipaddress
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, unquote, urlsplit

import httpx

from app.config import Settings
from app.errors import AppError

FETCH_CHUNK = 1024 * 1024  # 1 MiB: the streaming unit and the MAX_UPLOAD_MB unit
FETCH_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
MAX_URL_CHARS = 4096
LOCAL_SUFFIXES = (".localhost", ".local", ".localdomain", ".internal", ".lan", ".home.arpa")


def new_temp_path(upload_dir: Path) -> Path:
    """A fresh path under <upload_dir>/.tmp/."""
    tmp_dir = upload_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir / uuid.uuid4().hex


def fetch_public_url(url: str, upload_dir: Path, settings: Settings, *, http_client: Any = None) -> tuple[Path, str]:
    """Download a public HTTPS object to a temp file; returns it with the file name from the URL
    path. Refused with 400 before any request: control characters or whitespace, a malformed URL,
    anything but https, credentials, an IP literal or local host name, a host off S3_ALLOWED_HOSTS
    (empty refuses every URL). Refused with 400 after asking: a redirect (never followed), a 4xx
    answer (403, 404, 410: a broken link), an empty body, more than MAX_UPLOAD_MB. A 5xx answer,
    a DNS, connect or read failure or a timeout is transient: 500 fetch_failed. The temp file is
    removed on any error.

    Note: host names are checked, not resolved, so the allowlist is the boundary; resolve and
    pin the address if an allowed domain could ever point inside the network.
    """
    url = url.strip().replace(" ", "%20")
    parts = _check_url(url, settings.s3_allowed_hosts)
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


def _check_url(url: str, allowed_hosts: str) -> SplitResult:
    allowed = [name.strip().strip(".").lower() for name in allowed_hosts.split(",") if name.strip().strip(".")]
    if not allowed:
        raise _refused("S3_ALLOWED_HOSTS is empty: public URL fetches are disabled.")
    if not url or len(url) > MAX_URL_CHARS or any(char.isspace() or unicodedata.category(char) == "Cc" for char in url):
        raise _refused("The URL is empty, too long, or contains whitespace or control characters.")
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - parsing the port raises ValueError when it is malformed
    except ValueError as exc:
        raise _refused("The URL is malformed.") from exc
    host = parts.hostname or ""
    if parts.scheme != "https":
        raise _refused("Only https URLs are accepted.")
    if "@" in parts.netloc:
        raise _refused("URLs with credentials are refused.")
    if not host:
        raise _refused("The URL is malformed.")
    if _is_ip(host) or host == "localhost" or host.endswith(LOCAL_SUFFIXES) or "." not in host:
        raise _refused("IP addresses and local host names are refused.")
    if not any(host == name or host.endswith(f".{name}") for name in allowed):
        raise _refused(f"The host {host} is not on S3_ALLOWED_HOSTS.")
    return parts


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _download(client: Any, url: str, path: Path, max_bytes: int) -> None:
    """HEAD when the server answers it, then a streamed GET into `path`. Transport errors and 5xx
    answers are transient (500); every other refusal is permanent (400)."""
    size = 0
    try:
        head = client.head(url, follow_redirects=False, timeout=FETCH_TIMEOUT)
        _check_redirect(head)
        if head.is_success:  # anything else: HEAD unsupported (or a GET-only signed URL); GET decides
            _check_length(head, max_bytes)
        with client.stream("GET", url, follow_redirects=False, timeout=FETCH_TIMEOUT) as response:
            _check_redirect(response)
            if response.status_code >= 500:
                raise AppError(500, "fetch_failed", f"The file server answered HTTP {response.status_code}; retry later.")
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
        raise AppError(500, "fetch_failed", "The file could not be downloaded; retry later.") from exc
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
    return AppError(400, "file_too_large", f"The file exceeds the {max_bytes // FETCH_CHUNK} MB upload limit.")


def _empty() -> AppError:
    return AppError(400, "empty_file", "The file at the URL is empty.")
