"""Calibration → compilation → verification, exposed as an asynchronous job (plan §4.1).

``POST /api/bundles/{task}/{version}/compile`` runs :class:`FHECompilerStage` on a fitted
pipeline built from the request spec, then writes ``preprocessor.joblib`` + ``client.zip``
+ ``server.zip`` + the schema-v2 manifest as one atomic ``.hebundle`` directory and
registers it as a ``candidate`` version.

Two refusals happen **before** the job exists, because a job failure is a slow way to learn
that a request was impossible:

* a ``ciphertext_format`` this pin cannot execute (``tfhe-rs`` on concrete-python 2.10);
* a version name that is already taken (a compile never overwrites a bundle).

The circuit is arch-specific machine code: the manifest records ``os``/``arch``/``device``
and promotion is gated on them (:mod:`hesurrogate.bundle.registry`).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from ..config import settings
from ..deps import not_found, require_user, task_access, unprocessable
from ..fhe import CIPHERTEXT_FORMATS, FHEInputError, compile_bundle
from ..jobs import job_manager
from ..schemas.experiments import CompileRequest

router = APIRouter(
    prefix="/api/bundles",
    tags=["compilation"],
    dependencies=[Depends(task_access)],
)


@router.post("/{task_name}/{version}/compile", status_code=202)
def compile_version(
    task_name: str,
    version: str,
    body: CompileRequest,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Compile a spec into ``bundles/<task>/<version>.hebundle`` as a job.

    Nothing is written until calibration, compilation and the simulation gate all run: a
    failed compile returns a completed job whose result says ``passed: false`` and carries
    the stage report, and no bundle directory (a half-bundle that looks loadable is worse
    than no bundle).
    """
    if body.ciphertext_format not in CIPHERTEXT_FORMATS:
        raise unprocessable(
            f"ciphertext_format {body.ciphertext_format!r} is refused on concrete-python "
            f"2.10 (TFHE-rs radix compiles but predicts wrong labels, and its bridge "
            f"panics). Supported: {list(CIPHERTEXT_FORMATS)}.",
            reason="unsupported-ciphertext-format",
        )
    from ..fhe import FHESpec

    payload = {
        "estimator": body.estimator,
        "fhe_search_space": body.fhe_search_space.model_dump(),
        "model_params": body.model_params,
        "client_steps": body.client_steps,
        "evaluation_mode": body.evaluation_mode,
        "random_state": body.random_state,
    }
    try:
        spec = FHESpec.from_payload(payload)
    except FHEInputError as error:
        raise unprocessable(str(error), reason="fhe-request-refused") from error

    def factory(_job_id: str):
        def run() -> dict[str, Any]:
            return compile_bundle(
                task_name,
                version,
                spec,
                calibration_partition=body.calibration_partition,
                target_partition=body.partition,
                n_verify_samples=body.n_verify_samples,
                ciphertext_format=body.ciphertext_format,
                rust_export=body.rust_export,
                verify_execute=body.verify_execute,
                register=body.register_bundle,
            )

        return run

    def metadata(job_id: str) -> dict[str, Any]:
        return {
            "version": version,
            "estimator": spec.estimator,
            "spec": spec.to_dict(),
            "requested_by": principal.username,
            "ciphertext_format": body.ciphertext_format,
            "via_mlir": bool(body.via_mlir),
            "rust_export": bool(body.rust_export),
            "verify_execute": bool(body.verify_execute),
        }

    # Refuse an existing version before submitting; the child checks again, because two
    # compilations may be queued at once.
    from hesurrogate.bundle.registry import HEModelRegistry

    from ..fhe import settings_registry_root

    registry = HEModelRegistry(settings_registry_root())
    if registry.bundle_path(task_name, version).exists():
        raise unprocessable(
            f"bundle {version!r} already exists for task {task_name!r}; pick a new version",
            reason="version-taken",
        )

    job_id = job_manager.submit(
        task_name,
        "fhe_compile",
        factory,
        metadata_factory=metadata,
        label=body.label or f"compile {version}",
        isolation="process",
        deadline_s=float(settings.job_timeout_seconds) or None,
    )
    return {"job_id": job_id, "status": "queued", "kind": "fhe_compile", "version": version}


@router.get("/{task_name}/compile/{job_id}")
def compile_status(task_name: str, job_id: str) -> dict[str, Any]:
    """Status and result of one compilation job."""
    record = job_manager.get(job_id)
    if record is None or record.get("task_name") != task_name:
        raise not_found(f"No compilation job {job_id!r} for task {task_name!r}")
    return {
        "job_id": job_id,
        "status": record.get("status"),
        "version": record.get("version"),
        "result": record.get("result"),
        "error": record.get("error"),
        "log_counts": record.get("log_counts"),
    }
