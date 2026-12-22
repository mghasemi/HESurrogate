"""Architecture-aware registry: promotion, the recompile hook, and the index view.

Promotion is where an FHE registry differs from a plain model registry. A compiled
``server.zip`` is machine code compiled for one ``os``/``arch``/``device`` triple; promoting
it to a serving host with a different triple produces a deployment that fails at the first
inference. :meth:`hesurrogate.bundle.registry.HEModelRegistry.promote` refuses that, and this
router surfaces the refusal as 409 with the mismatched fields, plus the two honest ways
forward: recompile on this host, or move the record only (explicitly).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from SKSurrogate.modelbundle import REGISTRY_STATES

from hesurrogate.bundle.registry import ArchitectureMismatchError, HEModelRegistry

from ..config import settings
from ..deps import not_found, task_access, unprocessable
from ..fhe import FHEInputError, load_task_data

router = APIRouter(
    prefix="/api/registry",
    tags=["registry"],
    dependencies=[Depends(task_access)],
)


class PromoteRequest(BaseModel):
    """Lifecycle transition for one registered version."""

    state: str = "staging"
    #: Move the record even though the circuit cannot run here. Still not a working
    #: deployment — the response says so.
    allow_cross_architecture: bool = False


class RecompileRequest(BaseModel):
    """Recompile a registered circuit on this host from its saved quantised model."""

    partition: str = "calibration"
    new_version: str | None = None


def _registry() -> HEModelRegistry:
    return HEModelRegistry(settings.registry_dir)


@router.get("/{task_name}")
def registry_task(task_name: str) -> dict[str, Any]:
    """Versions, lifecycle aliases, history and the host triple promotion is checked against."""
    registry = _registry()
    try:
        versions = registry.versions(task_name)
        aliases = registry.named_aliases(task_name)
    except KeyError as error:
        raise not_found(str(error)) from error
    return {
        "task_name": task_name,
        "host": registry.host_target,
        "versions": versions,
        "aliases": registry.summary(task_name)["aliases"],
        "named_aliases": aliases,
        "history": registry.history(task_name),
    }


@router.post("/{task_name}/{version}/promote")
def promote(task_name: str, version: str, request: PromoteRequest) -> dict[str, Any]:
    """Promote a version, refusing a circuit built for another architecture.

    A refusal is a 409 that names the mismatched fields and the two legitimate remedies. It
    is not a warning: on the other host, ``server.zip`` cannot execute at all.
    """
    if request.state not in REGISTRY_STATES:
        raise unprocessable(
            f"state must be one of {sorted(REGISTRY_STATES)}", reason="unknown-state"
        )
    registry = _registry()
    try:
        promoted = registry.promote(
            task_name,
            version,
            request.state,
            allow_cross_architecture=request.allow_cross_architecture,
        )
    except KeyError as error:
        raise not_found(str(error)) from error
    except ArchitectureMismatchError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    recorded = registry.version_target(task_name, promoted)
    return {
        "task_name": task_name,
        "version": promoted,
        "state": request.state,
        "host": registry.host_target,
        "target": recorded,
        "cross_architecture_record_only": bool(
            request.allow_cross_architecture and recorded != registry.host_target
        ),
        "note": (
            "promoting with allow_cross_architecture moves the record only; the recorded "
            "server.zip still cannot execute on this host"
            if request.allow_cross_architecture
            else "the recorded circuit matches this host's os/arch/device"
        ),
    }


@router.post("/{task_name}/{version}/recompile")
def recompile(task_name: str, version: str, request: RecompileRequest) -> dict[str, Any]:
    """Recompile on this host and register the result as a new version.

    This is the arch-mismatch remedy: the circuit cannot be re-targeted, so it is rebuilt
    from the saved quantised model plus a calibration partition with the same coverage. It
    compiles, so it runs through ``hesurrogate.control.worker`` in a child process.
    """
    from hesurrogate.control.worker import SubprocessError, run_in_subprocess

    try:
        X_cal, _, _, metadata = load_task_data(task_name, request.partition)
    except FHEInputError as error:
        raise unprocessable(str(error), reason="dataset-unusable") from error

    def _job(payload: dict[str, Any]) -> dict[str, Any]:
        registry = HEModelRegistry(settings.registry_dir)
        bundle = registry.load_version(payload["task_name"], payload["version"], verify=True)
        if payload.get("new_version"):
            bundle.model_version = payload["new_version"]
        compiled = bundle.recompile(payload["X_cal"])
        compiled.task_name = payload["task_name"]
        new_version = registry.register(compiled)
        return {
            "task_name": payload["task_name"],
            "from_version": payload["version"],
            "version": new_version,
            "target": registry.version_target(payload["task_name"], new_version),
            "metrics": compiled.metrics,
        }

    try:
        return run_in_subprocess(
            _job,
            {
                "task_name": task_name,
                "version": version,
                "new_version": request.new_version,
                "X_cal": X_cal,
            },
        )
    except SubprocessError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get("/{task_name}/aliases")
def aliases(task_name: str) -> dict[str, Any]:
    """Lifecycle aliases (``production``/``staging``/...) and what each resolves to."""
    registry = _registry()
    try:
        return {"task_name": task_name, "named_aliases": registry.named_aliases(task_name)}
    except KeyError as error:
        raise not_found(str(error)) from error
