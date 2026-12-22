"""Asynchronous explainability reports: Markdown, JSON, LaTeX and ZIP (plan §5.2).

The report is generated from the **simulated** circuit (Phase 5's diagnostics query
``predict_simulate``) and it carries its own FHE configuration section, so a reader can tell
which numbers are simulated, what ``n_bits``/``p_error`` produced them, and which diagnostics
were *not applicable by design* rather than failed.

Generation is a job because it is dominated by the number of simulated calls, not by model
size (measured on this stack: a full report ~33 s over 120 rows). The files land under
``reports/<task>/<job_id>/`` and are served back by ``GET /api/reports/{task}/{job_id}/...``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import FileResponse

from hesurrogate.explain.report import build_report

from .. import partitions as store
from ..config import settings
from ..deps import not_found, require_user, resolve_bundle, task_access, unprocessable
from ..fhe import FHEInputError, load_task_data
from ..jobs import job_manager

router = APIRouter(
    prefix="/api/reports",
    tags=["reports"],
    dependencies=[Depends(task_access)],
)


class ExplainReportRequest(BaseModel):
    """What to compute and how much of it."""

    version: str
    partition: str = "test"
    title: str = "HESurrogate explainability report"
    importance: bool = True
    pdp_features: list[str] | None = None
    ale_features: list[str] | None = None
    pdp_grid: int = Field(default=25, ge=2, le=100)
    bins: int = Field(default=20, ge=2, le=100)
    local_rows: int = Field(default=1, ge=0, le=20)
    sensitivity: Literal["sobol", "morris", "delta", "off"] = "off"
    sensitivity_samples: int = Field(default=128, ge=8, le=2048)
    max_rows: int = Field(default=300, ge=10, le=5000)
    pdf: bool = False


def _generate(task_name: str, request: ExplainReportRequest, directory: Path) -> dict[str, Any]:
    """Build the report and write it (runs in the job's child process).

    The child compiles nothing, but it does call the simulator thousands of times; it also
    needs the same storage root as the parent, which the job runner sets from the
    environment before importing ``api``.
    """
    try:
        X, y, features, metadata = load_task_data(task_name, request.partition)
    except FHEInputError as error:
        raise ValueError(str(error)) from error
    if request.max_rows and len(X) > request.max_rows:
        X = X[: request.max_rows]
        y = y[: request.max_rows]
        metadata = {**metadata, "rows_used": int(request.max_rows), "truncated": True}
    bundle = resolve_bundle(task_name, model_version=request.version, verify=True)
    report = build_report(
        bundle,
        X,
        y,
        title=request.title,
        importance=request.importance,
        pdp_features=request.pdp_features,
        ale_features=request.ale_features,
        pdp_grid=request.pdp_grid,
        bins=request.bins,
        local_rows=request.local_rows,
        sensitivity=None if request.sensitivity == "off" else request.sensitivity,
        sensitivity_samples=request.sensitivity_samples,
    )
    paths = report.save(directory, pdf=request.pdf, figures=True, overwrite=True)
    return {
        "task_name": task_name,
        "version": request.version,
        "partition": request.partition,
        "mode": report.mode,
        "dataset": metadata,
        "features": features,
        "paths": paths,
        "directory": str(directory),
        "diagnostics": {
            entry: payload
            for entry, payload in report.to_dict().items()
            if entry not in ("title", "mode", "fhe", "model_label")
        },
        "limitations": report.limitations,
    }


@router.post("/{task_name}/explain", status_code=202)
def explain_report(
    task_name: str,
    request: ExplainReportRequest,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Launch report generation as a job and return its id."""
    try:
        load_task_data(task_name, request.partition)
    except FHEInputError as error:
        raise unprocessable(str(error), reason="dataset-unusable") from error

    def factory(job_id: str):
        def run() -> dict[str, Any]:
            return _generate(task_name, request, settings.task_report_dir(task_name, job_id))

        return run

    def metadata(job_id: str) -> dict[str, Any]:
        return {
            "version": request.version,
            "partition": request.partition,
            "requested_by": principal.username,
            "report_dir": str(settings.task_report_dir(task_name, job_id)),
        }

    job_id = job_manager.submit(
        task_name,
        "explain_report",
        factory,
        metadata_factory=metadata,
        label=request.title,
        # Report generation compiles nothing, but it is long and CPU-bound; the process
        # backend keeps a wall-clock deadline meaningful and the event loop free.
        isolation="process",
        deadline_s=float(settings.job_timeout_seconds) or None,
    )
    return {"job_id": job_id, "status": "queued", "kind": "explain_report"}


@router.get("/{task_name}/{job_id}")
def report_status(task_name: str, job_id: str) -> dict[str, Any]:
    """Status of a report job and, when finished, the files it produced."""
    record = job_manager.get(job_id)
    if record is None or record.get("task_name") != task_name:
        raise not_found(f"No report job {job_id!r} for task {task_name!r}")
    return {
        "job_id": job_id,
        "status": record.get("status"),
        "result": record.get("result"),
        "error": record.get("error"),
    }


@router.get("/{task_name}/{job_id}/{filename}")
def report_file(
    task_name: str,
    job_id: str,
    filename: Literal["report.md", "results.json", "report.tex", "report.pdf", "report.zip"],
) -> FileResponse:
    """Download one produced file (404 when the job has not produced it)."""
    record = job_manager.get(job_id)
    if record is None or record.get("task_name") != task_name:
        raise not_found(f"No report job {job_id!r} for task {task_name!r}")
    if record.get("status") != "completed":
        raise HTTPException(
            status_code=409, detail=f"Report job {job_id!r} is {record.get('status')}"
        )
    directory = settings.task_report_dir(task_name, job_id)
    candidate = directory / filename
    if not candidate.is_file():
        # A PDF is only present when it was requested (LuaLaTeX is optional); say so rather
        # than pretending the report does not exist.
        raise not_found(f"{filename} was not produced for job {job_id!r}")
    media = {
        "report.md": "text/markdown",
        "results.json": "application/json",
        "report.tex": "application/x-tex",
        "report.pdf": "application/pdf",
        "report.zip": "application/zip",
    }[filename]
    return FileResponse(candidate, media_type=media, filename=filename)


@router.get("/{task_name}/partitions")
def report_partitions(task_name: str) -> dict[str, Any]:
    """Partitions an explainability report can be built on."""
    return {"task_name": task_name, "partitions": store.list_partitions(task_name)}
