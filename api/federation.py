"""Federation imports: storage and validation of party ``.modelcard`` archives.

Side of the FHE boundary: **control plane / coordinator, plaintext**. Uploads are untrusted:
validation runs through :func:`hesurrogate.federation.load_model_card_bytes` (JSON + ``.npz``
only, no pickle/joblib, declared shapes checked before allocation), then the validated archive
is unpacked atomically to::

    $HESURROGATE_API_HOME/federation/<task>/imports/<import_id>/
        modelcard.json  arrays.npz  manifest.json  upload.json

``upload.json`` records the uploader, time, archive SHA-256, byte count and original filename.
The archive itself is validated before anything is written, and a failed write never leaves a
partial import directory behind.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hesurrogate.federation import ModelCard, ModelCardError, load_model_card_bytes
from hesurrogate.federation.model_card import MEMBERS
from hesurrogate.federation.model_card import load_model_card_from_directory as _load_dir

from .config import settings
from .safety import safe_segment

__all__ = [
    "ImportCapError",
    "max_modelcard_bytes",
    "imports_root",
    "import_dir",
    "list_imports",
    "get_import",
    "save_import",
    "delete_import",
    "load_import_card",
]


class ImportCapError(ValueError):
    """The task already holds the maximum number of imported model cards."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def max_modelcard_bytes() -> int:
    """Configured archive/array cap in bytes (``HESURROGATE_MAX_MODELCARD_MB``)."""
    return int(settings.max_modelcard_mb) * 1024 * 1024


def imports_root(task_name: str) -> Path:
    """Directory holding every import of one task."""
    return settings.task_federation_dir(task_name, kind="imports")


def import_dir(task_name: str, import_id: str) -> Path:
    """Directory of one import (``import_id`` validated as a path segment)."""
    return imports_root(task_name) / safe_segment(import_id, "import id")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _describe(directory: Path, upload: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    descriptor = _read_json(directory / "modelcard.json") or {}
    arrays = descriptor.get("arrays") if isinstance(descriptor.get("arrays"), dict) else {}
    return {
        "import_id": upload.get("import_id") or directory.name,
        "task_name": upload.get("task_name"),
        "filename": upload.get("filename"),
        "uploader": upload.get("uploader"),
        "uploaded_at": upload.get("uploaded_at"),
        "bytes": upload.get("bytes"),
        "sha256": upload.get("sha256"),
        "schema_version": descriptor.get("schema_version"),
        "family": descriptor.get("family"),
        "party_id": descriptor.get("party_id"),
        "created_at": descriptor.get("created_at"),
        "n_features": descriptor.get("n_features"),
        "feature_names": descriptor.get("feature_names"),
        "dtypes": descriptor.get("dtypes"),
        "preprocessor_sha256": descriptor.get("preprocessor_sha256"),
        "hyperparams": descriptor.get("hyperparams"),
        "n_arrays": len(arrays),
        "arrays": arrays,
        "files": manifest.get("files"),
    }


def list_imports(task_name: str) -> list[dict[str, Any]]:
    """Every import of a task, newest first."""
    root = imports_root(task_name)
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        return records
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        upload = _read_json(directory / "upload.json")
        if upload is None:
            continue
        manifest = _read_json(directory / "manifest.json") or {}
        records.append(_describe(directory, upload, manifest))
    records.sort(key=lambda item: (item.get("uploaded_at") or "", item["import_id"]), reverse=True)
    return records


def get_import(task_name: str, import_id: str) -> dict[str, Any] | None:
    """One import's metadata, or ``None`` when it does not exist."""
    directory = import_dir(task_name, import_id)
    upload = _read_json(directory / "upload.json")
    if upload is None:
        return None
    manifest = _read_json(directory / "manifest.json") or {}
    return _describe(directory, upload, manifest)


def save_import(
    task_name: str,
    payload: bytes,
    *,
    filename: str | None = None,
    uploader: str = "anonymous",
) -> dict[str, Any]:
    """Validate one ``.modelcard`` archive and store it unpacked, atomically.

    Args:
        task_name: Task the card belongs to.
        payload: Raw archive bytes.
        filename: Original upload filename (recorded, never used as a path).
        uploader: Username recorded in ``upload.json``.

    Returns:
        The import record (as returned by :func:`get_import`).

    Raises:
        ModelCardError: The archive failed validation; nothing is stored.
        ImportCapError: The task already holds ``HESURROGATE_MAX_IMPORTS_PER_TASK`` imports.
    """
    limit = max_modelcard_bytes()
    card: ModelCard = load_model_card_bytes(payload, max_bytes=limit)
    existing = list_imports(task_name)
    cap = int(settings.max_imports_per_task)
    if len(existing) >= cap:
        raise ImportCapError(
            f"task {task_name!r} already holds {len(existing)} model-card imports; the limit "
            f"is {cap} (raise HESURROGATE_MAX_IMPORTS_PER_TASK or delete an import)"
        )
    root = imports_root(task_name)
    root.mkdir(parents=True, exist_ok=True)
    import_id = uuid.uuid4().hex[:12]
    while (root / import_id).exists():  # pragma: no cover - collision is astronomically rare
        import_id = uuid.uuid4().hex[:12]
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name in MEMBERS:
                (staging / name).write_bytes(archive.read(name))
        upload = {
            "import_id": import_id,
            "task_name": task_name,
            "filename": filename or "modelcard.modelcard",
            "uploader": uploader,
            "uploaded_at": _now(),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        (staging / "upload.json").write_text(
            json.dumps(upload, indent=2, sort_keys=True), encoding="utf-8"
        )
        final = root / import_id
        os.replace(staging, final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    record = get_import(task_name, import_id)
    assert record is not None  # just written
    record["summary"] = card.describe()
    return record


def delete_import(task_name: str, import_id: str) -> dict[str, Any]:
    """Delete one import directory and return the metadata that was removed.

    Raises:
        KeyError: When the import does not exist.
    """
    record = get_import(task_name, import_id)
    if record is None:
        raise KeyError(f"no federation import {import_id!r} for task {task_name!r}")
    shutil.rmtree(import_dir(task_name, import_id))
    return record


def load_import_card(task_name: str, import_id: str) -> ModelCard:
    """Load the validated :class:`ModelCard` of a stored import.

    Raises:
        ModelCardError: When the stored files are missing or no longer validate.
    """
    directory = import_dir(task_name, import_id)
    if not (directory / "upload.json").is_file():
        raise ModelCardError(f"no federation import {import_id!r} for task {task_name!r}")
    return _load_dir(directory, max_bytes=max_modelcard_bytes())
