"""Research projects: hypotheses, append-only evidence, and FHE artifact references.

The plan keeps SKSurrogate's hypothesis lifecycle and extends the evidence records with FHE
artifacts: a bundle manifest digest, a gate verdict, a fidelity report. The lifecycle is::

    proposed → under_investigation → supported | contradicted | inconclusive

Two rules make the record trustworthy:

* **Evidence is append-only.** A hypothesis is not edited to fit the result; a new record is
  appended and the status is changed explicitly. Each entry carries what it references (a
  bundle version, a job id, a gate verdict) so a reader can re-run the check rather than trust
  the summary.
* **Status changes are validated.** ``proposed`` may become ``under_investigation``;
  ``under_investigation`` may resolve to one of the three verdicts; a resolved hypothesis can
  be reopened only as ``under_investigation``. Everything else is a 409 naming the allowed
  transition.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..config import settings
from ..deps import not_found, require_user, unprocessable

router = APIRouter(prefix="/api/projects", tags=["projects"])

#: Allowed hypothesis transitions (see the module docstring).
STATUSES = ("proposed", "under_investigation", "supported", "contradicted", "inconclusive")
TRANSITIONS: dict[str, tuple[str, ...]] = {
    "proposed": ("under_investigation",),
    "under_investigation": ("supported", "contradicted", "inconclusive"),
    "supported": ("under_investigation",),
    "contradicted": ("under_investigation",),
    "inconclusive": ("under_investigation",),
}


class ProjectCreate(BaseModel):
    """A research question, its hypothesis, and the task it concerns."""

    title: str = Field(min_length=3, max_length=200)
    question: str = Field(min_length=3, max_length=2000)
    hypothesis: str = Field(min_length=3, max_length=4000)
    task_name: str | None = None
    decision: str | None = Field(
        default=None,
        description="What would make this hypothesis actionable (a threshold, a deployment).",
    )


class ProjectPatch(BaseModel):
    """The only mutable fields: status, decision and free-form notes."""

    status: str | None = None
    decision: str | None = None
    notes: str | None = None


class EvidenceAppend(BaseModel):
    """One appended observation, with the artifacts it references."""

    kind: Literal["experiment", "compilation", "evaluation", "fidelity", "gate", "note"]
    summary: str = Field(min_length=1, max_length=4000)
    #: ``version`` / ``job_id`` / ``gate`` / ``manifest_digest`` / ``fidelity`` — verbatim,
    #: so a reader can re-open the artifact instead of trusting the prose.
    refs: dict[str, Any] = Field(default_factory=dict)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _path(project_id: str) -> Path:
    safe = "".join(
        character for character in project_id if character.isalnum() or character in "-_"
    )
    if not safe or safe != project_id:
        raise not_found(f"no project {project_id!r}")
    return settings.projects_dir / f"{safe}.json"


def _read(project_id: str) -> dict[str, Any]:
    path = _path(project_id)
    if not path.is_file():
        raise not_found(f"no project {project_id!r}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=409, detail=f"project {project_id!r} is unreadable: {error}"
        ) from error


def _write(document: dict[str, Any]) -> dict[str, Any]:
    path = _path(document["project_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)
    return document


@router.post("", status_code=201)
def create_project(body: ProjectCreate, principal=Depends(require_user())) -> dict[str, Any]:
    """Open a research project in ``proposed`` state."""
    project_id = uuid.uuid4().hex[:12]
    document = {
        "project_id": project_id,
        "title": body.title,
        "question": body.question,
        "hypothesis": body.hypothesis,
        "task_name": body.task_name,
        "decision": body.decision,
        "status": "proposed",
        "notes": None,
        "created_at": _now(),
        "created_by": principal.username,
        "updated_at": _now(),
        "evidence": [],
    }
    return _write(document)


@router.get("")
def list_projects(status: str | None = None) -> dict[str, Any]:
    """Every project, newest first, optionally filtered by status."""
    if status is not None and status not in STATUSES:
        raise unprocessable(f"status must be one of {list(STATUSES)}", reason="unknown-status")
    documents = []
    directory = settings.projects_dir
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            # The listing is an index: evidence bodies stay out of it.
            documents.append(
                {key: value for key, value in document.items() if key != "evidence"}
                | {"evidence_count": len(document.get("evidence") or [])}
            )
    if status is not None:
        documents = [item for item in documents if item.get("status") == status]
    return {
        "projects": sorted(documents, key=lambda item: item.get("created_at") or "", reverse=True)
    }


@router.get("/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    """One project with its full evidence trail."""
    return _read(project_id)


@router.patch("/{project_id}")
def update_project(
    project_id: str, body: ProjectPatch, principal=Depends(require_user())
) -> dict[str, Any]:
    """Move the hypothesis through its lifecycle, or edit the decision/notes."""
    document = _read(project_id)
    changed: list[str] = []
    if body.status is not None:
        if body.status not in STATUSES:
            raise unprocessable(f"status must be one of {list(STATUSES)}", reason="unknown-status")
        current = document.get("status", "proposed")
        if body.status != current:
            allowed = TRANSITIONS.get(current, ())
            if body.status not in allowed:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"cannot move a project from {current!r} to {body.status!r}; "
                        f"allowed: {list(allowed) or 'none'}"
                    ),
                )
            document.setdefault("history", []).append(
                {"from": current, "to": body.status, "at": _now(), "by": principal.username}
            )
            document["status"] = body.status
            changed.append("status")
    if body.decision is not None:
        document["decision"] = body.decision
        changed.append("decision")
    if body.notes is not None:
        document["notes"] = body.notes
        changed.append("notes")
    document["updated_at"] = _now()
    _write(document)
    return {**document, "changed": changed}


@router.post("/{project_id}/evidence", status_code=201)
def append_evidence(
    project_id: str, body: EvidenceAppend, principal=Depends(require_user())
) -> dict[str, Any]:
    """Append one observation. Existing entries are never rewritten."""
    document = _read(project_id)
    entry = {
        "evidence_id": uuid.uuid4().hex[:12],
        "kind": body.kind,
        "summary": body.summary,
        "refs": body.refs,
        "recorded_at": _now(),
        "recorded_by": principal.username,
    }
    document.setdefault("evidence", []).append(entry)
    document["updated_at"] = _now()
    _write(document)
    return {"project_id": project_id, "evidence": entry, "count": len(document["evidence"])}
