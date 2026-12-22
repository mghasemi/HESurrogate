"""Global structured-log view across jobs (the Web UI Logs page).

Per-job logs already exist at ``/api/jobs/{job_id}/logs``; this router adds the cross-job
query the observability page needs: severity subsets, task/kind/job/project/text filters
and a cheap poll for live tail. It reuses :meth:`api.logs.JobLogStore.query` and applies
task ACL visibility from the job records, so a caller only sees logs of jobs belonging to
tasks they may view.

``project_id`` narrows the scan to jobs referenced by that project's append-only evidence
(``refs.job_id``). A project with no job references therefore returns no log lines — it
does not silently fall back to every task job.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends

from .. import acl, logs
from ..config import settings
from ..deps import not_found, require_user
from ..jobs import job_manager

router = APIRouter(prefix="/api/logs", tags=["logs"])

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _zero_counts() -> dict[str, int]:
    return {name: 0 for name in LEVELS}


def _project_job_ids(project_id: str, principal) -> list[str]:
    """Jobs referenced by a project's evidence, after project view authorization."""
    acl.require_view(acl.PROJECT, project_id, principal)
    safe = "".join(
        character for character in project_id if character.isalnum() or character in "-_"
    )
    if not safe or safe != project_id:
        raise not_found(f"no project {project_id!r}")
    path = settings.projects_dir / f"{safe}.json"
    if not path.is_file():
        raise not_found(f"no project {project_id!r}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise not_found(f"project {project_id!r} is unreadable: {error}") from error
    found: list[str] = []
    for entry in document.get("evidence") or []:
        refs = entry.get("refs") if isinstance(entry, dict) else None
        if isinstance(refs, dict) and isinstance(refs.get("job_id"), str):
            found.append(refs["job_id"])
    return found


@router.get("")
def query_logs(
    job_id: str | None = None,
    task_name: str | None = None,
    kind: str | None = None,
    project_id: str | None = None,
    level: str | None = None,
    levels: str | None = None,
    query: str | None = None,
    limit: int = 200,
    since_seq: int | None = None,
    principal=Depends(require_user()),
) -> dict:
    """Filtered entries plus per-level counts for the current job/task/project/text filters.

    ``counts`` covers the returned severity selection; ``counts_all`` covers every severity
    under the non-severity filters, which is what the severity chips display so clicking a
    chip does not hide the counts of the other levels.
    """
    all_jobs = job_manager.list()
    task_names = {
        str(record.get("task_name")) for record in all_jobs if record.get("task_name")
    }
    visible_tasks = set(acl.visible_ids(acl.TASK, task_names))
    visible_jobs = {
        str(record.get("job_id")): record
        for record in all_jobs
        if record.get("task_name") in visible_tasks and record.get("job_id")
    }

    if task_name is not None:
        if task_name not in visible_tasks:
            raise not_found(f"No such task: {task_name!r}")
        scan_ids = sorted(
            job for job, record in visible_jobs.items() if record.get("task_name") == task_name
        )
    elif job_id is not None:
        if job_id not in visible_jobs:
            raise not_found(f"No job {job_id!r} found")
        scan_ids = [job_id]
    elif project_id is not None:
        referenced = set(_project_job_ids(project_id, principal))
        scan_ids = sorted(referenced & set(visible_jobs))
    else:
        scan_ids = sorted(visible_jobs)

    if job_id is not None and task_name is not None and job_id not in scan_ids:
        raise not_found(f"No job {job_id!r} found for task {task_name!r}")

    if not scan_ids:
        return {"entries": [], "counts": _zero_counts(), "counts_all": _zero_counts(), "total": 0}

    try:
        counts_all = logs.store.query(
            job_ids=scan_ids,
            kind=kind,
            task_name=task_name,
            query_text=query,
            limit=1,
        )["counts"]
        page = logs.store.query(
            job_ids=scan_ids,
            level=level,
            levels=levels,
            kind=kind,
            task_name=task_name,
            query_text=query,
            limit=max(1, min(int(limit), 2000)),
            since_seq=since_seq,
        )
    except ValueError as error:  # unknown severity name
        from ..deps import unprocessable

        raise unprocessable(str(error), reason="unknown-log-level") from error
    return {**page, "counts_all": counts_all}
