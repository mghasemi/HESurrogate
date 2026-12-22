"""Task discovery for the Web UI's shared task picker.

The control plane has no task table: a task exists because something was stored under its
name (dataset partitions, registry entries, jobs, reports, checkpoints) or because a project
references it. This endpoint aggregates those sources so the UI dropdown can list them in
one round-trip instead of probing `/api/datasets/<guess>`.

Names are filtered through the task ACL — a caller only sees tasks they own or were granted,
and in open mode (authentication off) every known task is listed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .. import acl, audit, auth
from ..config import settings
from ..deps import not_found, require_user, unprocessable

router = APIRouter(prefix="/api", tags=["tasks"])

#: Per-task storage roots: a direct child directory is a task name.
_TASK_DIRECTORIES = (
    "datasets_dir",
    "bundles_dir",
    "registry_dir",
    "reports_dir",
    "checkpoints_dir",
)

#: Job and project records carry ``task_name`` inside the JSON document.
_RECORD_DIRECTORIES = ("jobs_dir", "projects_dir")


def _record_task(path: Path) -> str | None:
    """Read ``task_name`` from a job or project JSON record; ``None`` when unreadable."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    name = record.get("task_name")
    return name if isinstance(name, str) and name else None


def known_tasks() -> set[str]:
    """Every task name discoverable from storage right now."""
    names: set[str] = set()
    for attribute in _TASK_DIRECTORIES:
        directory = getattr(settings, attribute)
        if directory.is_dir():
            names.update(entry.name for entry in directory.iterdir() if entry.is_dir())
    for attribute in _RECORD_DIRECTORIES:
        directory = getattr(settings, attribute)
        if directory.is_dir():
            for path in directory.glob("*.json"):
                name = _record_task(path)
                if name:
                    names.add(name)
    return names


@router.get("/tasks")
def list_tasks() -> dict[str, list[str]]:
    """Sorted task names the caller may see (powers the shared task picker)."""
    return {"tasks": sorted(acl.visible_ids(acl.TASK, known_tasks()))}


class ShareRequest(BaseModel):
    """Grant one account a role on a task."""

    username: str = Field(min_length=1, max_length=64)
    role: Literal["viewer", "editor", "owner"] = "viewer"


def _require_known_task(task_name: str) -> None:
    if task_name not in known_tasks():
        raise not_found(f"No such task: {task_name!r}")


def _shares_response(task_name: str) -> dict:
    return {
        **acl.shares_payload(acl.TASK, task_name),
        "auth_enforced": bool(settings.auth_enforced),
    }


@router.get("/tasks/{task_name}/shares")
def list_task_shares(task_name: str, principal=Depends(require_user())) -> dict:
    """Owners/admins list who has which role on a task."""
    _require_known_task(task_name)
    acl.require_ownership(acl.TASK, task_name, principal)
    return _shares_response(task_name)


@router.post("/tasks/{task_name}/shares")
def grant_task_share(
    task_name: str, body: ShareRequest, principal=Depends(require_user())
) -> dict:
    """Grant (or change) one user's role on a task; audited as ``task.share``."""
    _require_known_task(task_name)
    acl.require_ownership(acl.TASK, task_name, principal)
    user = next(
        (item for item in auth.store().list_users() if item.get("username") == body.username),
        None,
    )
    if user is None:
        raise not_found(f"No such user: {body.username!r}")
    try:
        grant = acl.store().set_role(
            acl.TASK,
            task_name,
            int(user["user_id"]),
            body.role,
            granted_by=principal.user_id if principal.user_id is not None else None,
        )
    except acl.AclError as error:
        raise unprocessable(str(error), reason="invalid-share") from error
    audit.record(
        "task.share",
        principal=principal,
        task=task_name,
        target_user=body.username,
        target_user_id=int(user["user_id"]),
        role=body.role,
    )
    return {**_shares_response(task_name), "grant": grant}


@router.delete("/tasks/{task_name}/shares/{user_id}")
def revoke_task_share(
    task_name: str, user_id: int, principal=Depends(require_user())
) -> dict:
    """Remove one user's grant; the last owner cannot be removed."""
    _require_known_task(task_name)
    acl.require_ownership(acl.TASK, task_name, principal)
    grants = acl.store().list_grants(acl.TASK, task_name)
    grant = next((item for item in grants if int(item["user_id"]) == int(user_id)), None)
    if grant is None:
        raise not_found(f"No grant for user {user_id!r} on task {task_name!r}")
    if grant["role"] == "owner":
        owners = [item for item in grants if item["role"] == "owner"]
        if len(owners) <= 1:
            raise HTTPException(
                status_code=409,
                detail="cannot remove the last owner of a task; grant another owner first",
            )
    removed = acl.store().remove_role(acl.TASK, task_name, int(user_id))
    audit.record(
        "task.unshare",
        principal=principal,
        task=task_name,
        target_user_id=int(user_id),
        role=grant["role"],
    )
    return {**_shares_response(task_name), "removed": bool(removed)}
