"""Original files in local storage (dev): temp files, atomic moves and cleanup (PLAN.md §3.0, §3.8).

The client filename never appears in a path: originals live at <upload_dir>/<source_id>/<file_hash><ext>.
"""

import hashlib
import os
import shutil
import uuid
from pathlib import Path

StorageRef = dict[str, str]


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
