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
from pydantic import BaseModel, Field
from SKSurrogate.modelbundle import REGISTRY_STATES

from hesurrogate.bundle.registry import ArchitectureMismatchError, HEModelRegistry

from ..config import settings
from ..deps import current_principal, not_found, task_access, unprocessable
from ..fhe import FHEInputError, load_task_data

router = APIRouter(
    prefix="/api/registry",
    tags=["registry"],
    dependencies=[Depends(task_access)],
)


class PromoteRequest(BaseModel):
    """Lifecycle transition for one registered version.

    ``approvers`` is a list of free-text names recorded in the audit log (or the verified
    authenticated usernames once auth is enforced upstream). When ``required_approvals`` is
    greater than zero, at least that many **unique** approvers are required; the default of
    zero preserves the single-operator promotion path used by the API tests.
    """

    state: str = "staging"
    #: Move the record even though the circuit cannot run here. Still not a working
    #: deployment — the response says so.
    allow_cross_architecture: bool = False
    approvers: list[str] = Field(default_factory=list)
    required_approvals: int = Field(default=0, ge=0)


class RollbackRequest(BaseModel):
    """Point a lifecycle alias back at a prior version."""

    state: str
    model_version: str | None = None


class AliasRequest(BaseModel):
    """Point a user-chosen alias at a registered version."""

    name: str
    model_version: str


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
        audit = registry.audit_log(task_name)
    except KeyError as error:
        raise not_found(str(error)) from error
    return {
        "task_name": task_name,
        "host": registry.host_target,
        "versions": versions,
        "aliases": registry.summary(task_name)["aliases"],
        "named_aliases": aliases,
        "history": registry.history(task_name),
        "audit": audit,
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
    approvers = sorted({name.strip() for name in request.approvers if name.strip()})
    if request.required_approvals and len(approvers) < request.required_approvals:
        raise unprocessable(
            f"promotion to {request.state!r} requires {request.required_approvals} unique "
            f"approver(s); got {len(approvers)} ({approvers or 'none'})",
            reason="insufficient-approvals",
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
    recorded_approvals = []
    for approver in approvers:
        try:
            recorded_approvals.append(
                registry.record_approval(task_name, promoted, approver, state=request.state)
            )
        except KeyError:
            break
    return {
        "task_name": task_name,
        "version": promoted,
        "state": request.state,
        "host": registry.host_target,
        "target": recorded,
        "approvers": approvers,
        "required_approvals": request.required_approvals,
        "approvals_recorded": len(recorded_approvals),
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


@router.post("/{task_name}/rollback")
def rollback(task_name: str, request: RollbackRequest) -> dict[str, Any]:
    """Point a lifecycle alias back at a prior registered version and record the rollback."""
    if request.state not in REGISTRY_STATES:
        raise unprocessable(
            f"state must be one of {sorted(REGISTRY_STATES)}", reason="unknown-state"
        )
    registry = _registry()
    try:
        previous = registry.summary(task_name)["aliases"].get(request.state)
        registry.rollback(task_name, request.state, model_version=request.model_version)
        aliases = registry.summary(task_name)["aliases"]
    except KeyError as error:
        raise not_found(str(error)) from error
    return {
        "status": "rolled_back",
        "task_name": task_name,
        "state": request.state,
        "previous": previous,
        "model_version": aliases.get(request.state),
        "aliases": aliases,
        "note": (
            "the lifecycle alias now points at the requested version; the version's own state "
            "field is unchanged — use promote to change a version's state"
        ),
    }


@router.post("/{task_name}/aliases")
def set_alias(task_name: str, request: AliasRequest) -> dict[str, Any]:
    """Point a human-readable named alias (``baseline``, ``best-f1``) at a version."""
    registry = _registry()
    try:
        entry = registry.set_named_alias(
            task_name,
            request.name,
            request.model_version,
            actor=current_principal().username,
        )
    except KeyError as error:
        raise not_found(str(error)) from error
    except ValueError as error:
        raise unprocessable(str(error), reason="invalid-alias") from error
    return {"task_name": task_name, "name": request.name, **entry}


@router.delete("/{task_name}/aliases/{name}")
def delete_alias(task_name: str, name: str) -> dict[str, Any]:
    """Remove a user-chosen named alias; the version it pointed at is untouched."""
    registry = _registry()
    try:
        removed = registry.delete_named_alias(task_name, name)
    except KeyError as error:
        raise not_found(str(error)) from error
    return {"task_name": task_name, "name": name, **removed}


def _recompile_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Child-process body for :func:`recompile` (top-level so multiprocessing can pickle it)."""
    registry = HEModelRegistry(settings.registry_dir)
    bundle = registry.load_version(payload["task_name"], payload["version"], verify=True)
    compiled = bundle.recompile(payload["X_cal"])
    if payload.get("new_version"):
        compiled.model_version = payload["new_version"]
    compiled.task_name = payload["task_name"]
    new_version = registry.register(compiled)
    return {
        "task_name": payload["task_name"],
        "from_version": payload["version"],
        "version": new_version,
        "target": registry.version_target(payload["task_name"], new_version),
        "metrics": compiled.metrics,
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

    try:
        return run_in_subprocess(
            _recompile_job,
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
