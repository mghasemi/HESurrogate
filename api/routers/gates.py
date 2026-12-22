"""Quality gates: predictive thresholds **plus** the mandatory FHE gates (plan §5.3).

A gate is not a score. It is the set of conditions a version must satisfy before it may be
promoted, and each one is a separate verdict so a refusal names the thing that failed:

===============================  ============================================================
gate                             what it proves / refuses
===============================  ============================================================
``bundle_integrity``             every artifact's SHA-256 matches the schema-v2 manifest
``bit_width``                    the circuit's accumulator stays within the policy limit
``fidelity``                     the simulated circuit still agrees with the clear graph
``predictive``                   the bundle's own metrics clear the caller's thresholds
``encrypted_sanity``             optional: ``fhe="execute"`` reproduces the simulated decision
===============================  ============================================================

``encrypted_sanity`` is opt-in because it keygens and executes: it is the only claim in this
module that is *not* simulation, and it is nondeterministic across keygens — the gate compares
decisions plus a tolerance rather than asserting bit equality.

The evaluation runs in a child process: the gate needs a compiled circuit, recompiling is
main-thread-only, and the encrypted check keygens. Only the verdicts come back.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hesurrogate.control.worker import SubprocessError, run_in_subprocess

from ..deps import task_access
from ..diagnostics import diagnostic_job

router = APIRouter(
    prefix="/api/gates",
    tags=["quality-gates"],
    dependencies=[Depends(task_access)],
)

#: The accumulator width a release policy allows by default (bits).
DEFAULT_MAX_BIT_WIDTH = 32


class GateRequest(BaseModel):
    """Thresholds and FHE policy for one gate evaluation."""

    partition: str = "test"
    min_accuracy: float | None = None
    max_accuracy_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    min_label_agreement: float = Field(default=0.95, ge=0.0, le=1.0)
    max_bit_width: int = Field(default=DEFAULT_MAX_BIT_WIDTH, ge=4, le=64)
    require_encrypted_sanity: bool = False
    encrypted_tolerance: float = Field(default=0.05, ge=0.0, le=1.0)
    #: Rows the encrypted sanity check executes. Small on purpose: keygen dominates the cost.
    encrypted_rows: int = Field(default=3, ge=1, le=10)


@router.post("/{task_name}/{version}/evaluate")
async def evaluate_gates(task_name: str, version: str, request: GateRequest) -> dict[str, Any]:
    """Evaluate every gate and return one verdict per gate plus an overall pass.

    ``409`` is reserved for "this bundle cannot be gated at all" (no circuit, no calibration
    data); a *failed* gate is a ``200`` with ``passed: false`` and the failing gate named,
    because the caller asked for a verdict.
    """
    payload = {
        "kind": "gates",
        "task_name": task_name,
        "version": version,
        "partition": request.partition,
        "min_accuracy": request.min_accuracy,
        "max_accuracy_drop": request.max_accuracy_drop,
        "min_label_agreement": request.min_label_agreement,
        "max_bit_width": request.max_bit_width,
        "require_encrypted_sanity": request.require_encrypted_sanity,
        "encrypted_tolerance": request.encrypted_tolerance,
        "encrypted_rows": request.encrypted_rows,
    }
    try:
        return await run_in_threadpool(run_in_subprocess, diagnostic_job, payload)
    except SubprocessError as error:
        status = 422 if error.error_type in {"ValueError", "FHEInputError"} else 409
        raise HTTPException(status_code=status, detail=str(error)) from error
