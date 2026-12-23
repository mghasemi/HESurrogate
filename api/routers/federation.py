"""Federation routes (plan F1.3): restricted model-card imports per task.

Side of the FHE boundary: **control plane, plaintext**. An uploaded ``.modelcard`` is validated
by :mod:`api.federation` (no pickle/joblib; JSON + ``.npz`` only) before anything is stored.
The task-scoped ACL dependency requires ``viewer`` for reads and ``editor`` for uploads/deletes.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hesurrogate.control.worker import SubprocessError, run_in_subprocess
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

#: Subprocess error classes that mean "the request was impossible", not "the run failed".
_REFUSALS = {"AggregationError", "ModelCardError", "FHEInputError", "DpError", "ValueError"}


class PreprocessorPolicy(BaseModel):
    """How the coordinator defines the shared client preprocessor (never fitted on party data).

    ``identity`` (parties already emit the model input space); ``fit`` (fit ``transformer``
    once on a coordinator-owned partition named by ``partition``); ``supplied`` (reuse the
    ``preprocessor.joblib`` of a registered bundle named by ``source_version``).
    """

    kind: Literal["identity", "fit", "supplied"] = "identity"
    partition: str | None = None
    transformer: Literal["StandardScaler", "MinMaxScaler"] = "StandardScaler"
    source_version: str | None = None


class DpPolicy(BaseModel):
    """Opt-in one-shot Gaussian DP for the released averaged parameters (plan F3).

    Off by default; ``enabled`` without ``epsilon`` is refused. ``delta`` defaults to
    ``1e-5`` and ``clip_norm`` to ``1.0``; both are validated by the aggregator
    (``delta < min(0.1, 1/n_parties)``). ``seed`` is for tests; production uses OS entropy.
    """

    enabled: bool = False
    epsilon: float | None = None
    delta: float = 1e-5
    clip_norm: float = 1.0
    seed: int | None = None


class AggregateRequest(BaseModel):
    """Request body for ``POST /api/federation/{task}/aggregate``."""

    strategy: Literal["mean", "sample_weighted", "forest_union"] = "mean"
    import_ids: list[str] | None = None
    weights: dict[str, float] | None = None
    preprocessor: PreprocessorPolicy = Field(default_factory=PreprocessorPolicy)
    dp: DpPolicy = Field(default_factory=DpPolicy)
    n_bits: int = Field(default=4, ge=2, le=8)
    partition: str = "train"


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


@router.post("/{task_name}/aggregate", status_code=201)
async def aggregate(
    task_name: str,
    body: AggregateRequest,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Aggregate stored imports into an immutable draft (plan F2.3).

    Runs in a spawned child process's main thread (Concrete tracing). The response is the
    draft record; compile it with ``POST /api/bundles/{task}/{version}/compile`` passing
    ``federation_aggregation=<aggregation_id>``. A schema/preprocessor/weights refusal is a
    422; fewer than two imports is a 409.
    """
    available = store.list_imports(task_name)
    if body.import_ids is None:
        import_ids = [row["import_id"] for row in available]
    else:
        import_ids = [str(item) for item in body.import_ids]
        if len(set(import_ids)) != len(import_ids):
            raise unprocessable("import_ids must be unique", reason="duplicate-import")
        known = {row["import_id"] for row in available}
        missing = [item for item in import_ids if item not in known]
        if missing:
            raise not_found(
                f"unknown federation imports for task {task_name!r}: {missing}"
            )
    if len(import_ids) < 2:
        if body.dp.enabled:
            raise unprocessable(
                "DP-enabled aggregation needs at least two parties; "
                f"task {task_name!r} has {len(import_ids)} selected",
                reason="dp-single-party",
            )
        raise HTTPException(
            status_code=409,
            detail=(
                f"aggregation needs at least two stored imports; task {task_name!r} has "
                f"{len(import_ids)} selected (upload more .modelcards or pass import_ids)"
            ),
        )
    aggregation_id = uuid.uuid4().hex[:12]
    payload = {
        "task_name": task_name,
        "aggregation_id": aggregation_id,
        "import_ids": import_ids,
        "strategy": body.strategy,
        "weights": body.weights,
        "preprocessor": body.preprocessor.model_dump(),
        "dp": body.dp.model_dump(),
        "n_bits": int(body.n_bits),
        "partition": body.partition,
        "requested_by": principal.username,
    }
    try:
        result = await run_in_threadpool(run_in_subprocess, store.aggregation_job, payload)
    except SubprocessError as error:
        status = 422 if error.error_type in _REFUSALS else 409
        raise HTTPException(status_code=status, detail=str(error)) from error
    audit.record(
        "federation.aggregate",
        principal=principal,
        task=task_name,
        aggregation_id=aggregation_id,
        strategy=result.get("strategy"),
        n_parties=result.get("n_parties"),
        schema_sha256=result.get("schema_sha256"),
        preprocessor_sha256=result.get("preprocessor_sha256"),
    )
    return result


@router.get("/{task_name}/aggregations")
def list_aggregations(task_name: str) -> dict[str, Any]:
    """Every aggregation draft of the task (metadata only, newest first)."""
    aggregations = store.list_aggregations(task_name)
    return {"task_name": task_name, "aggregations": aggregations, "count": len(aggregations)}


@router.get("/{task_name}/aggregations/{aggregation_id}")
def get_aggregation(task_name: str, aggregation_id: str) -> dict[str, Any]:
    """One aggregation's full ``federation.json`` document plus its draft file names."""
    record = store.get_aggregation(task_name, aggregation_id)
    if record is None:
        raise not_found(
            f"no federation aggregation {aggregation_id!r} for task {task_name!r}"
        )
    return record
