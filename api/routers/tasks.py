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

from fastapi import APIRouter

from .. import acl
from ..config import settings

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
