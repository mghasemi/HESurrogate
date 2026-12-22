"""The Phase-6 dashboard surface: experiment leaderboard, registry views, dashboard page.

These routes predate the API plan's domain routers and are kept **as the migration
bridge** so the shipped single-file dashboard keeps working while datasets, experiments,
compilation, bundles, keys and inference land around it. Everything here is honest about
what it does: the search runs in a spawned child process (main-thread-only tracer), and
the registry views read manifests and checksums without ever loading a plaintext model.

``POST /api/experiments`` here runs one synchronous search against an inline dataset. The
plan's asynchronous, job-backed ``POST /api/experiments/{task}/run`` is a *different*
endpoint in :mod:`api.routers.experiments`; this one is retired once the dashboard is
ported to the job API.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hesurrogate.bundle.he_bundle import verify_he_bundle
from hesurrogate.control.worker import SubprocessError, run_in_subprocess
from hesurrogate.runtime.server import RuntimePool

from ..experiments import ExperimentSpec, run_experiment

router = APIRouter(tags=["dashboard"])


class DatasetPayload(BaseModel):
    """Inline dataset for a development experiment (bounded by ``api.experiments.LIMITS``)."""

    features: list[list[float]]
    target: list[float | int]


class ExperimentPayload(BaseModel):
    """The experiment request the dashboard posts."""

    estimator: str = "LogisticRegression"
    n_bits_min: int = 2
    n_bits_max: int = 6
    max_bit_width: int | None = 24
    max_latency_ms: float | None = None
    p_error: float | None = None
    error_mode: str = "p_error"
    max_iter: int = Field(default=4, ge=1, le=20)
    min_evals: int = Field(default=2, ge=1, le=20)
    cv: int = Field(default=3, ge=2, le=5)
    simulate: bool = True
    random_state: int = 0
    dataset: DatasetPayload


def _registry_root(request: Request) -> str | None:
    """The registry this app was configured with, or ``None``."""
    root = getattr(request.app.state, "registry_root", None)
    return None if root is None else str(root)


@router.get("/api/experiments")
def list_experiments(request: Request, limit: int = 50) -> dict[str, Any]:
    """Leaderboard rows, newest first."""
    return {"experiments": request.app.state.store.rows(limit=limit)}


@router.post("/api/experiments")
async def create_experiment(payload: ExperimentPayload, request: Request) -> dict[str, Any]:
    """Run one search and append its leaderboard row.

    The search runs in a spawned child process, not in this event loop or a worker thread:
    concrete-python initialises its tracer's thread-local state only in a process's main
    thread, so compiling anywhere else raises ``AttributeError: '_thread._local' object
    has no attribute 'stack'`` (measured; see :mod:`hesurrogate.control.worker`).
    """
    try:
        spec = ExperimentSpec.from_payload(payload.model_dump(exclude={"dataset"}))
        features = np.asarray(payload.dataset.features, dtype=float)
        labels = np.asarray(payload.dataset.target)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        row = await run_in_threadpool(run_in_subprocess, run_experiment, features, labels, spec)
    except SubprocessError as error:
        status = 400 if error.error_type == "ValueError" else 409
        raise HTTPException(status_code=status, detail=str(error)) from error
    except TimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error
    request.app.state.store.append(row)
    return row


@router.get("/api/registry")
def registry_models(request: Request) -> dict[str, Any]:
    """Bundles in the registry with checksums, target and circuit counters."""
    root = _registry_root(request)
    if root is None:
        return {"models": [], "note": "no registry configured (set HESURROGATE_REGISTRY_ROOT)"}
    from pathlib import Path

    if not Path(root).is_dir():
        return {"models": [], "note": "registry directory does not exist yet"}
    return {"models": RuntimePool(root).models()}


@router.get("/api/registry/{task_name}/{model_version}")
def registry_bundle(task_name: str, model_version: str, request: Request) -> dict[str, Any]:
    """One bundle's server-side metadata."""
    root = _registry_root(request)
    if root is None:
        raise HTTPException(status_code=404, detail="no registry configured")
    try:
        return RuntimePool(root).server(task_name, model_version).metadata()
    except Exception as error:  # noqa: BLE001 - every lookup failure is a 404 here
        raise HTTPException(status_code=404, detail=f"{type(error).__name__}: {error}") from error


@router.get("/api/registry/{task_name}/{model_version}/verify")
def registry_verify(task_name: str, model_version: str, request: Request) -> dict[str, Any]:
    """Checksum verdict for one bundle, fail-closed."""
    root = _registry_root(request)
    if root is None:
        raise HTTPException(status_code=404, detail="no registry configured")
    try:
        path = RuntimePool(root).resolve(task_name, model_version)
        return verify_he_bundle(path)
    except Exception as error:  # noqa: BLE001 - every lookup failure is a 404 here
        raise HTTPException(status_code=404, detail=f"{type(error).__name__}: {error}") from error


@router.get("/", include_in_schema=False)
def dashboard(request: Request) -> FileResponse:
    """The single-file dashboard."""
    index_html = getattr(request.app.state, "webui_dir", None)
    if index_html is None or not index_html.is_file():
        raise HTTPException(status_code=404, detail=f"webui not found at {index_html}")
    return FileResponse(index_html, media_type="text/html")
