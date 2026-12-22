"""Explainability and sensitivity over the **simulated** circuit (plan §5.2).

These diagnostics answer "what is this circuit doing?" and they do it by querying
``predict_simulate`` — the compiled circuit replayed in the Virtual Library — never the
unquantised float model. A permutation importance computed on the float model would describe
a model nobody deploys.

Everything here is development-side and plaintext: the rows are client features. The server
runtime refuses live row-level explanations by design (see
:data:`hesurrogate.runtime.server.policy.EXCLUDED_SERVER_WORKFLOWS`), because the serving
process never has plaintext to permute.

Two costs shape the design. Expense is dominated by the number of simulated calls rather than
by model size (measured on this stack: a PDP at 25 grid points over 120 rows cost ~11 s), so
every route takes an explicit row/repeat budget. And the circuit is unreachable from a request
handler — a compiled circuit cannot be pickled and compilation is main-thread-only — so each
request recompiles the bundle's recorded model in a child process and reports
``recompiled: true`` instead of claiming to describe the shipped machine code.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hesurrogate.control.worker import SubprocessError, run_in_subprocess

from ..deps import task_access, unprocessable
from ..diagnostics import diagnostic_job

router = APIRouter(
    prefix="/api/explain",
    tags=["explain"],
    dependencies=[Depends(task_access)],
)

#: Methods whose indices this API knows how to compute.
SENSITIVITY_METHODS = ("sobol", "morris", "delta")


class GlobalRequest(BaseModel):
    """Permutation importance, PDP and ALE over simulated predictions."""

    partition: str = "test"
    n_repeats: int = Field(default=5, ge=1, le=30)
    features: list[str] | None = None
    pdp_features: list[str] | None = None
    ale_features: list[str] | None = None
    grid_resolution: int = Field(default=25, ge=2, le=100)
    bins: int = Field(default=20, ge=2, le=100)
    max_rows: int = Field(default=300, ge=10, le=5000)


class SensitivityRequest(BaseModel):
    """Sobol / Morris / delta indices over simulated predictions."""

    partition: str = "test"
    method: str = "sobol"
    samples: int = Field(default=64, ge=8, le=2048)
    max_rows: int = Field(default=300, ge=10, le=5000)
    features: list[str] | None = None


async def _run(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one diagnostic in a child process and map its failure to an HTTP status."""
    try:
        return await run_in_threadpool(run_in_subprocess, diagnostic_job, payload)
    except SubprocessError as error:
        status = 422 if error.error_type in {"ValueError", "FHEInputError"} else 409
        raise HTTPException(status_code=status, detail=str(error)) from error


@router.post("/{task_name}/{version}/global")
async def global_explanations(
    task_name: str, version: str, request: GlobalRequest
) -> dict[str, Any]:
    """Permutation importance, partial dependence and ALE on the simulated circuit."""
    return await _run(
        {
            "kind": "global",
            "task_name": task_name,
            "version": version,
            "partition": request.partition,
            "n_repeats": request.n_repeats,
            "features": request.features,
            "pdp_features": request.pdp_features,
            "ale_features": request.ale_features,
            "grid_resolution": request.grid_resolution,
            "bins": request.bins,
            "max_rows": request.max_rows,
        }
    )


@router.post("/{task_name}/{version}/sensitivity")
async def sensitivity(task_name: str, version: str, request: SensitivityRequest) -> dict[str, Any]:
    """SALib indices (Sobol, Morris, delta) over simulated circuit outputs."""
    if request.method not in SENSITIVITY_METHODS:
        raise unprocessable(
            f"method must be one of {list(SENSITIVITY_METHODS)}", reason="unknown-method"
        )
    return await _run(
        {
            "kind": "sensitivity",
            "task_name": task_name,
            "version": version,
            "partition": request.partition,
            "method": request.method,
            "samples": request.samples,
            "max_rows": request.max_rows,
            "features": request.features,
        }
    )
