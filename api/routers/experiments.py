"""FHE-aware experiment endpoints: catalogue, asynchronous search, leaderboard, baseline.

Every route here is **plaintext search** with **simulated evaluation**. A job's
``leaderboard`` block therefore reports ``accuracy_clear`` (concrete-ml's quantised graph
with FHE disabled) next to ``accuracy_simulated`` (the compiled circuit replayed in the
Virtual Library) and the signed delta between them — never a single unlabelled number.

Compile-bearing work is submitted with ``isolation="process"``: concrete-python's tracer
is main-thread-local, so a search that compiles inside a threadpool thread raises
``AttributeError: '_thread._local' object has no attribute 'stack'`` (measured). That is
also why a run is a job rather than a request that blocks.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from .. import partitions as store
from ..config import settings
from ..deps import (
    bad_request,
    not_found,
    require_user,
    task_access,
    unprocessable,
)
from ..fhe import FHEInputError, FHESpec, catalog_payload, load_task_data, run_search
from ..jobs import job_manager
from ..schemas.experiments import (
    ExperimentRequest,
    FHESearchSpace,
    SearchEffort,
)

router = APIRouter(
    prefix="/api/experiments",
    tags=["experiments"],
    dependencies=[Depends(task_access)],
)

#: Job kinds this router owns (used by the resume route and the leaderboard).
EXPERIMENT_KINDS = ("fhe_experiment", "fhe_baseline")


def _spec_from_request(body: ExperimentRequest) -> FHESpec:
    """Translate the request into the validated spec, mapping refusals to 422."""
    payload = body.model_dump()
    try:
        return FHESpec.from_payload(payload)
    except FHEInputError as error:
        raise unprocessable(str(error), reason="fhe-request-refused") from error


def _check_task(task_name: str, body: ExperimentRequest) -> None:
    """Refuse an unrunnable request *before* a job exists (a job failure is a 500-shaped wait)."""
    try:
        load_task_data(task_name, body.partition)
    except FHEInputError as error:
        raise unprocessable(str(error), reason="dataset-unusable") from error


def _submit(task_name: str, body: ExperimentRequest, kind: str, *, actor: str) -> dict[str, Any]:
    """Submit a compile-bearing search as an isolated child process."""
    spec = _spec_from_request(body)
    _check_task(task_name, body)
    request_payload = body.model_dump()
    partition = body.partition

    def factory(_job_id: str):
        def run() -> dict[str, Any]:
            # Re-validated in the child: the payload crossed a process boundary and this is
            # the copy that actually decides what runs.
            from ..config import settings as _settings

            return run_search(
                task_name,
                FHESpec.from_payload(request_payload),
                partition=partition,
                checkpoint_dir=str(_settings.task_checkpoint_dir(task_name, _job_id)),
            )

        return run

    def metadata(job_id: str) -> dict[str, Any]:
        return {
            "estimator": spec.estimator,
            "partition": partition,
            "evaluation_mode": spec.evaluation_mode,
            "spec": spec.to_dict(),
            "requested_by": actor,
            # Enough to re-submit the identical request after a pause/failure.
            "resume": {"request": request_payload, "checkpoint_job_id": job_id},
        }

    job_id = job_manager.submit(
        task_name,
        kind,
        factory,
        metadata_factory=metadata,
        label=body.label or f"{spec.estimator} search",
        isolation="process",
        deadline_s=float(settings.job_timeout_seconds) or None,
    )
    return {"job_id": job_id, "status": "queued", "kind": kind, "spec": spec.to_dict()}


@router.get("/catalog")
def catalog() -> dict[str, Any]:
    """FHE-compilable estimators, client steps, presets and the shared limits.

    Restricted to :func:`hesurrogate.adapters.catalog.get_catalog`: an estimator outside
    that allow-list cannot be compiled, so offering it here would only produce failing
    experiments. The ``fhe_notes`` text describes the traced op-graph — it carries no
    timing or PBS-count claim, which need the compiled circuit.
    """
    return catalog_payload()


@router.post("/{task_name}/run", status_code=202)
def run_experiment(
    task_name: str,
    body: ExperimentRequest,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Launch an ``EOA``/``SurrogateRandomCV`` search as a background job.

    Returns ``202`` with the job id; poll ``GET /api/jobs/{job_id}`` and read
    ``GET /api/experiments/{task}/{job_id}/leaderboard`` for the ranked candidate. The
    response is a *submission*, not a result: nothing has been fitted yet.
    """
    return _submit(task_name, body, "fhe_experiment", actor=principal.username)


@router.post("/{task_name}/baseline", status_code=202)
def run_baseline(
    task_name: str,
    body: ExperimentRequest,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Fit one candidate with no search (a fixed 4-bit default) as a named baseline.

    A baseline is the number every searched candidate has to beat, and it must come from
    the same pipeline shape: one CV fold count, one preprocessing chain, one bit-width.
    """
    baseline = body.model_copy(
        update={
            "fhe_search_space": FHESearchSpace(n_bits_min=4, n_bits_max=4),
            "search": SearchEffort(cv=2, max_iter=1, min_evals=1),
            "label": body.label or "baseline",
        }
    )
    return _submit(task_name, baseline, "fhe_baseline", actor=principal.username)


@router.get("/{task_name}/{job_id}/leaderboard")
def leaderboard(task_name: str, job_id: str) -> dict[str, Any]:
    """The ranked candidate of a finished experiment job.

    ``409`` while the job is still running (there is nothing to rank yet) and when it
    failed (the failure is the answer, and the job record carries it).
    """
    record = job_manager.get(job_id)
    if record is None or record.get("task_name") != task_name:
        raise not_found(f"No experiment job {job_id!r} for task {task_name!r}")
    status = record.get("status")
    if status in ("queued", "running"):
        raise HTTPException(status_code=409, detail=f"Job {job_id!r} is still {status}")
    if status != "completed":
        last = (str(record.get("error") or "").strip().splitlines() or ["no detail"])[-1]
        raise HTTPException(
            status_code=409, detail=f"Job {job_id!r} is {status}: {last}"
        )
    result = record.get("result") or {}
    return {
        "job_id": job_id,
        "task_name": task_name,
        "status": status,
        "leaderboard": result.get("leaderboard"),
        "candidates": result.get("candidates") or [],
        "dataset": result.get("dataset"),
        "spec": result.get("spec"),
        "audit": result.get("audit"),
    }


@router.post("/{task_name}/{job_id}/resume", status_code=202)
def resume_experiment(
    task_name: str, job_id: str, principal=Depends(require_user())
) -> dict[str, Any]:
    """Re-submit a paused/failed/interrupted experiment job from its saved request.

    Resume is a domain operation, not a generic job mutation: only this router knows what
    the saved request means and how to rebuild it. The checkpoint itself (an ``.eoa``
    file) is not reused across a process that died — the row records that a resume is a
    fresh run with the identical request, which is why the response says so.
    """
    record = job_manager.get(job_id)
    if record is None or record.get("task_name") != task_name:
        raise not_found(f"No experiment job {job_id!r} for task {task_name!r}")
    if job_manager.is_live(job_id):
        raise HTTPException(status_code=409, detail="Job is still running; stop it before resuming")
    if record.get("kind") not in EXPERIMENT_KINDS:
        raise HTTPException(status_code=409, detail="Only an experiment job can be resumed here")
    if record.get("status") not in ("paused", "failed", "interrupted", "timed_out"):
        # A completed job is a finished answer: re-running it is a *new* experiment, and
        # reporting it as a "resume" would hide that from the leaderboard.
        raise HTTPException(
            status_code=409,
            detail=(
                f"Job {job_id!r} is {record.get('status')}; only a paused, failed, "
                "interrupted or timed-out experiment can be resumed"
            ),
        )
    resume = record.get("resume")
    if not isinstance(resume, dict) or not isinstance(resume.get("request"), dict):
        raise HTTPException(status_code=409, detail="This job has no saved request to resume")
    body = ExperimentRequest(**resume["request"])
    submitted = _submit(task_name, body, str(record.get("kind")), actor=principal.username)
    return {
        **submitted,
        "resumed_from": job_id,
        "note": (
            "A resume re-submits the identical request in a fresh process; a search "
            "checkpoint from a dead process is not trusted."
        ),
    }


@router.get("/{task_name}/partitions")
def available_partitions(task_name: str) -> dict[str, Any]:
    """Partitions this task can search over, with the target they need."""
    config = store.read_task_config(task_name)
    if not config.get("target"):
        raise bad_request(
            f"task {task_name!r} has no target column; PUT /api/datasets/{task_name}/target"
        )
    return {"config": config, "partitions": store.list_partitions(task_name)}
