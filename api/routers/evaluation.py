"""Simulation-backed evaluation: nested CV, version comparison, clear-vs-FHE fidelity.

All three routes are **development-side and plaintext-search**: they load a partition in
plaintext, replay the fitted circuit in the Virtual Library (``fhe="simulate"``), and report
what that costs. None of them is a serving statistic — the server never sees these rows.

Two structural facts drive the implementation:

* a diagnostic needs a *compiled* circuit, a compiled circuit cannot be pickled, so the
  bundle's recorded quantised model is recompiled inside the request's child process and the
  response says ``recompiled: true``;
* compilation only works in a process's main thread, so the work runs through
  :func:`hesurrogate.control.worker.run_in_subprocess` rather than in the handler's thread.

The fidelity report is the one that keeps a project honest: it compares the genuine float
reference (``predict_float``) against the simulated circuit, so the gap is *quantisation and
PBS noise*, not the difference between two in-the-clear code paths.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hesurrogate.control.worker import SubprocessError, run_in_subprocess

from ..deps import not_found, task_access, unprocessable
from ..diagnostics import diagnostic_job
from ..fhe import FHEInputError, FHESpec, build_pipeline, load_task_data
from ..schemas.experiments import FHESearchSpace

router = APIRouter(
    prefix="/api/evaluation",
    tags=["evaluation"],
    dependencies=[Depends(task_access)],
)

#: Subprocess error classes that mean "the request was impossible", not "the run failed".
_REFUSALS = {"ValueError", "FHEInputError"}


class NestedCVRequest(BaseModel):
    """Repeated nested CV whose inner selection and outer scoring both compile."""

    estimator: str = "LogisticRegression"
    fhe_search_space: FHESearchSpace = Field(default_factory=FHESearchSpace)
    param_grid: dict[str, list[Any]] | None = None
    outer_splits: int = Field(default=3, ge=2, le=10)
    inner_splits: int = Field(default=3, ge=2, le=10)
    scoring: str | None = None
    partition: str = "train"
    calibration_fraction: float = Field(default=0.25, gt=0.0, lt=1.0)
    random_state: int = 0


class CompareRequest(BaseModel):
    """Paired comparison of two registered versions on the same rows."""

    version_a: str
    version_b: str
    partition: str = "test"


class FidelityRequest(BaseModel):
    """Clear-vs-simulated fidelity of one version."""

    partition: str = "test"
    n_bins: int = Field(default=10, ge=3, le=50)


def _diagnostic(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one diagnostic in a child process, mapping its failure to an HTTP status."""
    try:
        return run_in_subprocess(diagnostic_job, payload)
    except SubprocessError as error:
        status = 422 if error.error_type in _REFUSALS else 409
        raise HTTPException(status_code=status, detail=str(error)) from error


def _nested_cv(task_name: str, request: NestedCVRequest) -> dict[str, Any]:
    """Fit → compile → score across nested folds (this runs in a child process)."""
    from hesurrogate.explain.nested import nested_cv_score

    spec = FHESpec.from_payload(
        {
            "estimator": request.estimator,
            "fhe_search_space": request.fhe_search_space.model_dump(),
        }
    )
    X, y, features, metadata = load_task_data(task_name, request.partition)

    def factory(**params):
        overrides = {key: value for key, value in params.items() if value is not None}
        if not overrides:
            return build_pipeline(spec)
        from dataclasses import replace

        return build_pipeline(replace(spec, model_params={**spec.model_params, **overrides}))

    result = nested_cv_score(
        factory,
        X,
        y,
        request.param_grid,
        outer_splits=request.outer_splits,
        inner_splits=request.inner_splits,
        scoring=request.scoring,
        calibration_fraction=request.calibration_fraction,
        random_state=request.random_state,
    ).to_dict()
    return {
        "task_name": task_name,
        "partition": request.partition,
        "mode": "simulate",
        "spec": spec.to_dict(),
        "dataset": metadata,
        "features": features,
        "nested_cv": result,
        "note": (
            "Every fold compiles its own circuit and scores it in the Virtual Library. "
            "Approximately-rounded circuits are not reproducible across compiles, so a "
            "one-point difference between two candidates is not a ranking."
        ),
    }


@router.post("/{task_name}/nested-cv")
async def nested_cv(task_name: str, request: NestedCVRequest) -> dict[str, Any]:
    """Repeated nested CV with ``fhe="simulate"`` scoring, run in a spawned child.

    The hop is not optional: every fold compiles, and concrete-python's tracer is
    main-thread-local, so a worker thread raises
    ``AttributeError: '_thread._local' object has no attribute 'stack'``.
    """
    try:
        return await run_in_threadpool(run_in_subprocess, _nested_cv, task_name, request)
    except SubprocessError as error:
        status = 422 if error.error_type in _REFUSALS else 409
        raise HTTPException(status_code=status, detail=str(error)) from error


@router.post("/{task_name}/compare")
def compare_versions(task_name: str, request: CompareRequest) -> dict[str, Any]:
    """Paired comparison of two versions: predictive scores *and* circuit cost.

    Paired means the same rows, in the same order, for both versions — a difference of
    accuracy on different splits is not a comparison. Circuit cost comes from each bundle's
    provenance, so a version that wins on accuracy but needs four times the bootstraps is
    visible in one place.
    """
    return _diagnostic(
        {
            "kind": "compare",
            "task_name": task_name,
            "version_a": request.version_a,
            "version_b": request.version_b,
            "partition": request.partition,
        }
    )


@router.post("/{task_name}/{version}/fidelity")
def fidelity(task_name: str, version: str, request: FidelityRequest) -> dict[str, Any]:
    """The Clear-vs-FHE Fidelity Report for one version.

    Compares the float model, the quantised in-the-clear graph and the simulated circuit:
    agreement, MAE/RMSE shift, calibration drift (ECE), plus the circuit's own counters.
    """
    return _diagnostic(
        {
            "kind": "fidelity",
            "task_name": task_name,
            "version": version,
            "partition": request.partition,
            "n_bins": request.n_bins,
        }
    )


@router.post("/{task_name}/check")
def check_dataset(task_name: str, partition: str = "test") -> dict[str, Any]:
    """Whether a partition can be evaluated at all (target, numerics, shape)."""
    try:
        _, y, features, metadata = load_task_data(task_name, partition)
    except FHEInputError as error:
        raise unprocessable(str(error), reason="dataset-unusable") from error
    return {"task_name": task_name, "dataset": metadata, "features": features, "rows": int(len(y))}


@router.get("/{task_name}/versions")
def versions(task_name: str) -> dict[str, Any]:
    """Versions that can be compared (state and target, from the registry index)."""
    from hesurrogate.bundle.registry import HEModelRegistry

    from ..config import settings

    registry = HEModelRegistry(settings.registry_dir)
    try:
        entries = registry.versions(task_name)
    except KeyError as error:
        raise not_found(str(error)) from error
    return {"task_name": task_name, "versions": entries}
