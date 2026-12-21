"""Optional MLflow adapter for split FHE bundles (plan §2 Phase 4.3).

MLflow's model format assumes one payload plus a flavor. An FHE deployment has two payloads
that are *not* interchangeable (``client.zip`` and ``server.zip``) and a manifest that ties
them to a calibration inputset, so the adapter logs them as run artifacts alongside a
``mlflow.json`` descriptor rather than pretending they are one ``MLmodel``.

The descriptor builder (:func:`mlflow_artifact_payload`) is a pure function and is tested
here. The logging path needs MLflow itself, which is an optional extra: the error names the
extra that installs it, per AGENTS.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hesurrogate.bundle.he_bundle import ARTIFACT_ROLES, HEModelBundle, manifest_path

__all__ = ["MLFLOW_EXTRA", "mlflow_artifact_payload", "export_mlflow_he"]

#: The pip extra that installs MLflow.
MLFLOW_EXTRA = "hesurrogate[mlflow]"


def mlflow_artifact_payload(bundle: HEModelBundle) -> dict[str, Any]:
    """The descriptor logged beside the split artifacts.

    Contains no checkpoint paths (MLflow owns those): it records what the artifacts *are*,
    what the manifest proves, and which target the circuit is valid for.
    """
    provenance = bundle.provenance()
    return {
        "flavor": "hesurrogate.split-fhe",
        "bundle_format_version": 1,
        "task_name": bundle.task_name or bundle.estimator_name,
        "estimator": bundle.estimator_name,
        "artifact_roles": dict(ARTIFACT_ROLES),
        "target": provenance.get("target"),
        "ciphertext_format": provenance.get("ciphertext_format"),
        "fhe": {
            "max_integer_bit_width": provenance.get("max_integer_bit_width"),
            "programmable_bootstrap_count": provenance.get("programmable_bootstrap_count"),
            "calibration": provenance.get("calibration"),
        },
        "metrics": dict(bundle.metrics),
        "known_gaps": list(bundle.known_gaps),
        "schema": bundle.feature_schema,
    }


def export_mlflow_he(
    bundle: HEModelBundle,
    bundle_path: str | Path,
    *,
    tracking_uri: str | None = None,
    experiment_name: str = "hesurrogate",
    run_name: str | None = None,
) -> dict[str, Any]:
    """Log a saved ``.hebundle`` directory to MLflow as run artifacts.

    Args:
        bundle: The in-memory bundle (its reports become the descriptor and metrics).
        bundle_path: The directory produced by :meth:`HEModelBundle.save`.
        tracking_uri: MLflow tracking URI; ``None`` uses MLflow's default.
        experiment_name: Experiment to create/use.
        run_name: Run name; defaults to ``<task>/<estimator>``.

    Returns:
        ``{"run_id", "artifact_uri", "descriptor"}`` from the finished run.

    Raises:
        ImportError: when MLflow is not installed, naming the extra that provides it.
    """
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - exercised via the extras check below
        raise ImportError(
            f"export_mlflow_he needs MLflow, which is an optional extra: "
            f"pip install '{MLFLOW_EXTRA}'. The bundle itself is complete and verifiable "
            "without it — MLflow only adds run tracking around the same files."
        ) from exc

    directory = Path(bundle_path)
    payload = mlflow_artifact_payload(bundle)
    descriptor = directory / "mlflow.json"
    descriptor.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name or f"{payload['task_name']}/{payload['estimator']}"):
        for name in ARTIFACT_ROLES:
            artifact = directory / name
            if artifact.is_file():
                mlflow.log_artifact(str(artifact))
        mlflow.log_artifact(str(manifest_path(directory)))
        mlflow.log_artifact(str(descriptor))
        for name, value in bundle.metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                mlflow.log_metric(name.replace("/", "_"), float(value))
        mlflow.set_tags(
            {
                "hesurrogate.estimator": payload["estimator"],
                "hesurrogate.target.arch": str(payload["target"].get("arch")),
                "hesurrogate.ciphertext_format": str(payload["ciphertext_format"]),
            }
        )
        run = mlflow.active_run()
        return {
            "run_id": run.info.run_id,
            "artifact_uri": run.info.artifact_uri,
            "descriptor": payload,
        }
