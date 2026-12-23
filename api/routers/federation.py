"""Federation routes (plan F1.3): restricted model-card imports per task.

Side of the FHE boundary: **control plane, plaintext**. An uploaded ``.modelcard`` is validated
by :mod:`api.federation` (no pickle/joblib; JSON + ``.npz`` only) before anything is stored.
The task-scoped ACL dependency requires ``viewer`` for reads and ``editor`` for uploads/deletes.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from hesurrogate.federation import ModelCardError

from .. import audit
from .. import federation as store
from ..config import settings
from ..deps import not_found, require_user, task_access, unprocessable
from ..uploads import read_upload

router = APIRouter(
    prefix="/api/federation",
    tags=["federation"],
    dependencies=[Depends(task_access)],
)


@router.post("/{task_name}/imports", status_code=201)
async def upload_import(
    task_name: str,
    file: Annotated[UploadFile, File(description=".modelcard archive")],
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Validate and store one party's ``.modelcard`` archive.

    The archive is read with a streaming cap (``HESURROGATE_MAX_MODELCARD_MB``), validated
    (schema, manifest hashes, array headers, no pickle) and unpacked atomically to
    ``federation/<task>/imports/<import_id>/``. Invalid archives answer 422 with the failing
    field or archive member in the detail; a full task answers 409.
    """
    limit = store.max_modelcard_bytes()
    payload = await read_upload(file, label=".modelcard", limit_bytes=limit)
    if not payload:
        raise unprocessable("The uploaded .modelcard is empty.", reason="empty-upload")
    try:
        record = await run_in_threadpool(
            store.save_import,
            task_name,
            payload,
            filename=file.filename,
            uploader=principal.username,
        )
    except ModelCardError as error:
        raise unprocessable(str(error), reason="invalid-modelcard") from error
    except store.ImportCapError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    audit.record(
        "federation.import",
        principal=principal,
        task=task_name,
        import_id=record["import_id"],
        bytes=record["bytes"],
        sha256=record["sha256"],
        family=record.get("family"),
        party_id=record.get("party_id"),
    )
    return record


@router.get("/{task_name}/imports")
def list_imports(task_name: str) -> dict[str, Any]:
    """Every stored import of the task (metadata only; newest first)."""
    imports = store.list_imports(task_name)
    return {
        "task_name": task_name,
        "imports": imports,
        "count": len(imports),
        "limit": int(settings.max_imports_per_task),
    }


@router.get("/{task_name}/imports/{import_id}")
def get_import(task_name: str, import_id: str) -> dict[str, Any]:
    """One import's metadata, array descriptors and manifest digest."""
    record = store.get_import(task_name, import_id)
    if record is None:
        raise not_found(f"no federation import {import_id!r} for task {task_name!r}")
    return record


@router.delete("/{task_name}/imports/{import_id}")
def delete_import(
    task_name: str, import_id: str, principal=Depends(require_user())
) -> dict[str, Any]:
    """Delete one stored import (its directory and metadata)."""
    try:
        record = store.delete_import(task_name, import_id)
    except KeyError as error:
        raise not_found(str(error)) from error
    audit.record(
        "federation.import.delete",
        principal=principal,
        task=task_name,
        import_id=import_id,
        sha256=record.get("sha256"),
    )
    return {"deleted": import_id, "task_name": task_name, "sha256": record.get("sha256")}
