"""Control plane: experiments, registry views, and the static dashboard (Phase 6.3).

This is a **host application**, not part of the installed library: it imports FastAPI and
is launched with ``uvicorn api.main:create_control_plane --factory``. The FHE serving
runtime is a separate app (`hesurrogate.runtime.server.app`) and is mounted here under
``/runtime`` so the dashboard's client-specs links work in a single process.

What the control plane may do: run plaintext searches, inspect registry manifests, show
circuit counters and checksums. What it may not do: see plaintext at inference time. The
``/runtime`` mount accepts ciphertexts only; this app has no inference route of its own.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from api.experiments import ExperimentSpec, ExperimentStore, run_experiment
from hesurrogate import __version__
from hesurrogate.bundle.he_bundle import verify_he_bundle
from hesurrogate.control.worker import SubprocessError, run_in_subprocess
from hesurrogate.runtime.server import RuntimePool
from hesurrogate.runtime.server.policy import policy_payload

__all__ = ["ExperimentPayload", "create_control_plane"]

_WEBUI = Path(__file__).resolve().parents[1] / "webui" / "index.html"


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


def create_control_plane(
    *,
    state_dir: str | Path | None = None,
    registry_root: str | Path | None = None,
    runtime_root: str | Path | None = None,
    mount_runtime: bool = True,
    webui_dir: str | Path | None = None,
) -> FastAPI:
    """Build the control-plane app.

    Args:
        state_dir: Where ``experiments.jsonl`` lives. Defaults to
            ``$HESURROGATE_STATE_DIR`` or ``./var``.
        registry_root: Registry whose bundles the dashboard lists. Defaults to
            ``$HESURROGATE_REGISTRY_ROOT``; without one the registry panel is empty and
            says why.
        runtime_root: Root for the mounted FHE runtime (defaults to ``registry_root``).
        mount_runtime: Mount ``/runtime`` when a root is available.
        webui_dir: Directory containing ``index.html`` (defaults to the repo's ``webui/``).

    Returns:
        The configured :class:`fastapi.FastAPI` application.
    """
    state = Path(state_dir or os.environ.get("HESURROGATE_STATE_DIR") or Path.cwd() / "var")
    store = ExperimentStore(state / "experiments.jsonl")
    registry = registry_root or os.environ.get("HESURROGATE_REGISTRY_ROOT")
    index_html = Path(webui_dir or _WEBUI)

    app = FastAPI(
        title="HESurrogate control plane",
        version=__version__,
        description=(
            "Plaintext search control plane and registry viewer. Encrypted inference is "
            "served by the mounted FHE runtime at /runtime and never accepts features."
        ),
    )
    app.state.store = store
    app.state.registry_root = registry

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "state_dir": str(state),
            "registry_root": None if registry is None else str(registry),
            "runtime_mounted": bool(mount_runtime and registry),
        }

    @app.get("/api/experiments")
    def list_experiments(limit: int = 50) -> dict[str, Any]:
        """Leaderboard rows, newest first."""
        return {"experiments": store.rows(limit=limit)}

    @app.post("/api/experiments")
    async def create_experiment(payload: ExperimentPayload) -> dict[str, Any]:
        """Run one search and append its leaderboard row.

        The search runs in a spawned child process, not in this event loop or a worker
        thread: concrete-python initialises its tracer's thread-local state only in a
        process's main thread, so compiling anywhere else raises ``AttributeError:
        '_thread._local' object has no attribute 'stack'`` (measured; see
        :mod:`hesurrogate.control.worker`).
        """
        try:
            spec = ExperimentSpec.from_payload(payload.model_dump(exclude={"dataset"}))
            features = np.asarray(payload.dataset.features, dtype=float)
            labels = np.asarray(payload.dataset.target)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        try:
            row = await run_in_threadpool(
                run_in_subprocess, run_experiment, features, labels, spec
            )
        except SubprocessError as error:
            status = 400 if error.error_type == "ValueError" else 409
            raise HTTPException(status_code=status, detail=str(error)) from error
        except TimeoutError as error:
            raise HTTPException(status_code=504, detail=str(error)) from error
        store.append(row)
        return row

    @app.get("/api/registry")
    def registry_models() -> dict[str, Any]:
        """Bundles in the registry with checksums, target and circuit counters."""
        if registry is None or not Path(registry).is_dir():
            return {
                "models": [],
                "note": "no registry configured (set HESURROGATE_REGISTRY_ROOT)",
            }
        return {"models": RuntimePool(registry).models()}

    @app.get("/api/registry/{task_name}/{model_version}")
    def registry_bundle(task_name: str, model_version: str) -> dict[str, Any]:
        """One bundle's server-side metadata."""
        if registry is None:
            raise HTTPException(status_code=404, detail="no registry configured")
        try:
            return RuntimePool(registry).server(task_name, model_version).metadata()
        except Exception as error:
            raise HTTPException(
                status_code=404, detail=f"{type(error).__name__}: {error}"
            ) from error

    @app.get("/api/registry/{task_name}/{model_version}/verify")
    def registry_verify(task_name: str, model_version: str) -> dict[str, Any]:
        """Checksum verdict for one bundle, fail-closed."""
        if registry is None:
            raise HTTPException(status_code=404, detail="no registry configured")
        try:
            path = RuntimePool(registry).resolve(task_name, model_version)
            return verify_he_bundle(path)
        except Exception as error:
            raise HTTPException(
                status_code=404, detail=f"{type(error).__name__}: {error}"
            ) from error

    @app.get("/api/policy")
    def policy() -> dict[str, Any]:
        """Server-side workflows this platform refuses, with their relocation."""
        return policy_payload(
            control_plane="plaintext search + registry",
            runtime="mounted at /runtime",
        )

    @app.get("/")
    def dashboard() -> FileResponse:
        """The single-file dashboard."""
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail=f"webui not found at {index_html}")
        return FileResponse(index_html, media_type="text/html")

    if mount_runtime and registry and Path(registry).is_dir():
        from hesurrogate.runtime.server.app import create_app as create_runtime

        app.mount("/runtime", create_runtime(runtime_root or registry))

    return app
