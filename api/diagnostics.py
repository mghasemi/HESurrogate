"""Diagnostics that need a compiled circuit, run in a spawned child process.

Every function here recompiles the bundle's recorded quantised model (a compiled circuit
cannot be pickled) and then replays it in the Virtual Library. Both halves are impossible in
a request handler:

* compilation raises ``AttributeError: '_thread._local' object has no attribute 'stack'``
  from any thread but a process's main thread (measured on concrete-python 2.10);
* the compiled pipeline itself cannot cross a process boundary (ctypes members).

So the whole diagnostic runs in a child, and only JSON comes back. That is why these routes
are a few hundred milliseconds even for a millisecond circuit — the hop is the price of asking
a question that requires compiling.

The single entry point is :func:`diagnostic_job`, which dispatches on ``payload["kind"]``.
Each branch returns a JSON-safe dict that names the circuit's provenance: a recompiled circuit
is a *new* compile of the same model, not the recorded machine code, and the response says so.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hesurrogate.explain.ale import accumulated_local_effects
from hesurrogate.explain.fidelity import fhe_fidelity_report
from hesurrogate.explain.importance import partial_dependence, permutation_importance
from hesurrogate.explain.sensitivity import sensitivity_indices

from .fhe import FHEInputError, load_compiled_bundle, load_task_data

__all__ = ["diagnostic_job"]


def _scores(bundle, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Clear (quantised graph, FHE off) and simulated (circuit replayed) scores."""
    from sklearn.metrics import accuracy_score, r2_score

    pipeline = bundle.pipeline
    estimator = pipeline.fhe_estimator
    task = (
        "classifier" if getattr(estimator, "_estimator_type", "") == "classifier" else "regressor"
    )
    score = accuracy_score if task == "classifier" else r2_score
    clear = np.asarray(pipeline.predict_clear(X))
    simulated = np.asarray(pipeline.predict_simulate(X)) if pipeline.is_compiled else None
    result: dict[str, Any] = {
        "task": task,
        "rows": int(len(y)),
        "accuracy_clear": float(score(y, clear)),
        "mode": "simulate" if simulated is not None else "clear",
    }
    if simulated is not None:
        result["accuracy_simulated"] = float(score(y, simulated))
        result["clear_vs_simulated_delta"] = result["accuracy_simulated"] - result["accuracy_clear"]
        result["label_agreement"] = float(np.mean(clear.ravel() == simulated.ravel()))
    return result


def _circuit(bundle) -> dict[str, Any]:
    provenance = bundle.provenance()
    return {
        "max_integer_bit_width": provenance.get("max_integer_bit_width"),
        "programmable_bootstrap_count": provenance.get("programmable_bootstrap_count"),
        "n_bits": provenance.get("n_bits"),
        "ciphertext_format": provenance.get("ciphertext_format"),
        "target": provenance.get("target"),
    }


def _fidelity(payload: dict[str, Any]) -> dict[str, Any]:
    X, y, _, metadata = load_task_data(payload["task_name"], payload["partition"])
    bundle, provenance = load_compiled_bundle(payload["task_name"], payload["version"])
    report = fhe_fidelity_report(bundle, X, y, n_bins=int(payload.get("n_bins", 10)))
    return {
        "task_name": payload["task_name"],
        "version": payload["version"],
        "partition": payload["partition"],
        "dataset": metadata,
        "circuit_provenance": provenance,
        "fidelity": report.to_dict(),
    }


def _global(payload: dict[str, Any]) -> dict[str, Any]:
    X, y, features, metadata = load_task_data(payload["task_name"], payload["partition"])
    bundle, provenance = load_compiled_bundle(payload["task_name"], payload["version"])
    max_rows = payload.get("max_rows") or 0
    if max_rows and len(X) > max_rows:
        X, y = X[:max_rows], y[:max_rows]
        metadata = {**metadata, "rows_used": int(max_rows), "truncated": True}

    importance = permutation_importance(
        bundle,
        X,
        y,
        n_repeats=int(payload.get("n_repeats", 5)),
        features=payload.get("features"),
        max_features=min(64, len(features)),
    ).to_dict()
    pdp_targets = payload.get("pdp_features") or [
        entry["feature"] for entry in importance.get("rows", [])[:2]
    ]
    pdp = {
        name: partial_dependence(
            bundle, X, name, grid_resolution=int(payload.get("grid_resolution", 25))
        ).to_dict()
        for name in pdp_targets
    }
    ale_targets = payload.get("ale_features") or pdp_targets
    curves = accumulated_local_effects(bundle, X, ale_targets, bins=int(payload.get("bins", 20)))
    ale = {getattr(curve, "feature", index): curve.to_dict() for index, curve in enumerate(curves)}
    return {
        "task_name": payload["task_name"],
        "version": payload["version"],
        "partition": payload["partition"],
        "mode": "simulate",
        "circuit_provenance": provenance,
        "dataset": metadata,
        "features": features,
        "importance": importance,
        "partial_dependence": pdp,
        "ale": ale,
        "note": (
            "Every number comes from the compiled circuit replayed with fhe='simulate'. "
            "Importance describes this circuit on this reference set; it is not a causal "
            "effect, and it is not an encrypted-execution measurement."
        ),
    }


def _sensitivity(payload: dict[str, Any]) -> dict[str, Any]:
    X, y, features, metadata = load_task_data(payload["task_name"], payload["partition"])
    bundle, provenance = load_compiled_bundle(payload["task_name"], payload["version"])
    max_rows = payload.get("max_rows") or 0
    if max_rows and len(X) > max_rows:
        X = X[:max_rows]
        metadata = {**metadata, "rows_used": int(max_rows), "truncated": True}
    result = sensitivity_indices(
        bundle,
        X,
        method=payload["method"],
        n_samples=int(payload.get("samples", 64)),
        features=payload.get("features"),
    ).to_dict()
    return {
        "task_name": payload["task_name"],
        "version": payload["version"],
        "partition": payload["partition"],
        "mode": "simulate",
        "circuit_provenance": provenance,
        "dataset": metadata,
        "features": features,
        "sensitivity": result,
    }


def _compare(payload: dict[str, Any]) -> dict[str, Any]:
    X, y, _, metadata = load_task_data(payload["task_name"], payload["partition"])
    a, provenance_a = load_compiled_bundle(payload["task_name"], payload["version_a"])
    b, provenance_b = load_compiled_bundle(payload["task_name"], payload["version_b"])
    scores_a, scores_b = _scores(a, X, y), _scores(b, X, y)
    clear_a = np.asarray(a.pipeline.predict_clear(X))
    clear_b = np.asarray(b.pipeline.predict_clear(X))
    agreement = float(np.mean(clear_a.ravel() == clear_b.ravel()))
    delta = None
    if "accuracy_simulated" in scores_a and "accuracy_simulated" in scores_b:
        delta = scores_b["accuracy_simulated"] - scores_a["accuracy_simulated"]
    return {
        "task_name": payload["task_name"],
        "partition": payload["partition"],
        "rows": int(len(y)),
        "dataset": metadata,
        "versions": {
            payload["version_a"]: {"metrics": scores_a, "circuit": _circuit(a)},
            payload["version_b"]: {"metrics": scores_b, "circuit": _circuit(b)},
        },
        "circuit_provenance": {
            payload["version_a"]: provenance_a,
            payload["version_b"]: provenance_b,
        },
        "decision_agreement_between_versions": agreement,
        "accuracy_delta_b": delta,
        "note": "scores are simulated (fhe='simulate'); both versions saw the same rows",
    }


def _encrypted_sanity(bundle, X, *, rows: int, tolerance: float) -> dict[str, Any]:
    sample = X[:rows]
    simulated = np.asarray(bundle.pipeline.predict_simulate(sample)).ravel()
    executed = np.asarray(bundle.pipeline.predict_fhe(sample)).ravel()
    agreement = float(np.mean(simulated == executed))
    differences = np.abs(simulated.astype(float) - executed.astype(float))
    return {
        "gate": "encrypted_sanity",
        "passed": bool(agreement >= 1.0 - tolerance),
        "detail": (
            f"{agreement:.3f} of {rows} encrypted decisions match the simulated ones "
            f"(tolerance {tolerance:.3f}); maximum absolute difference "
            f"{float(differences.max()) if differences.size else 0.0:.3f}"
        ),
        "decisions_matching": agreement,
        "rows": int(rows),
    }


def _gates(payload: dict[str, Any]) -> dict[str, Any]:
    from hesurrogate.bundle.he_bundle import verify_he_bundle
    from hesurrogate.bundle.registry import HEModelRegistry
    from hesurrogate.federation.dp import dp_label

    from .config import settings

    task_name, version = payload["task_name"], payload["version"]
    X, y, _, metadata = load_task_data(task_name, payload["partition"])
    bundle, provenance_record = load_compiled_bundle(task_name, version)
    registry = HEModelRegistry(settings.registry_dir)
    integrity = verify_he_bundle(registry.bundle_path(task_name, version))
    provenance = bundle.provenance()
    metrics = bundle.metrics or {}
    max_bit_width = provenance.get("max_integer_bit_width")
    agreement = metrics.get("label_agreement")
    simulated, clear = metrics.get("accuracy_simulated"), metrics.get("accuracy_clear")
    policy_bit_width = int(payload.get("max_bit_width", 32))
    required_agreement = float(payload.get("min_label_agreement", 0.95))
    max_drop = float(payload.get("max_accuracy_drop", 0.05))

    verdicts = [
        {
            "gate": "bundle_integrity",
            "passed": bool(integrity.get("verified")),
            "detail": "every artifact digest matches the manifest"
            if integrity.get("verified")
            else "artifact digests do not match the manifest",
            "manifest_digest": integrity.get("manifest_digest"),
        },
        {
            "gate": "bit_width",
            "passed": max_bit_width is not None and int(max_bit_width) <= policy_bit_width,
            "detail": f"max integer bit-width {max_bit_width} vs policy {policy_bit_width}",
            "observed": max_bit_width,
            "policy": policy_bit_width,
        },
        {
            "gate": "fidelity",
            "passed": agreement is not None and float(agreement) >= required_agreement,
            "detail": (
                f"clear-vs-simulated label agreement {agreement} vs required {required_agreement}"
            ),
            "observed": agreement,
            "required": required_agreement,
        },
    ]

    predictive_pass = True
    details: list[str] = []
    minimum = payload.get("min_accuracy")
    if minimum is not None:
        if simulated is None:
            predictive_pass = False
            details.append("no simulated accuracy recorded")
        else:
            predictive_pass = predictive_pass and float(simulated) >= float(minimum)
            details.append(
                f"simulated accuracy {float(simulated):.4f} vs required {float(minimum):.4f}"
            )
    if clear is not None and simulated is not None:
        drop = float(clear) - float(simulated)
        predictive_pass = predictive_pass and drop <= max_drop
        details.append(f"clear-vs-simulated drop {drop:.4f} vs allowed {max_drop:.4f}")
    verdicts.append(
        {
            "gate": "predictive",
            "passed": predictive_pass,
            "detail": "; ".join(details) or "no predictive threshold requested",
            "metrics": metrics,
        }
    )

    if payload.get("require_encrypted_sanity"):
        verdicts.append(
            _encrypted_sanity(
                bundle,
                X,
                rows=int(payload.get("encrypted_rows", 3)),
                tolerance=float(payload.get("encrypted_tolerance", 0.05)),
            )
        )
    else:
        verdicts.append(
            {
                "gate": "encrypted_sanity",
                "passed": True,
                "detail": (
                    "skipped: encryption is a separate claim and must be requested explicitly"
                ),
                "skipped": True,
                "mode": "simulate",
            }
        )
    failed = [item["gate"] for item in verdicts if not item["passed"]]
    federation_block = getattr(bundle, "federation", None) or {}
    dp_block = federation_block.get("dp") if isinstance(federation_block, dict) else None
    return {
        "task_name": task_name,
        "version": version,
        "partition": payload["partition"],
        "dataset": metadata,
        "passed": not failed,
        "failed_gates": failed,
        "gates": verdicts,
        "differential_privacy": dp_label(dp_block),
        "circuit_provenance": provenance_record,
        "mode": "simulate+execute" if payload.get("require_encrypted_sanity") else "simulate",
        "note": (
            "A skipped encrypted sanity check is not a passed one: this verdict covers only "
            "the gates listed with passed=true."
        ),
    }


#: Which payload ``kind`` each branch handles.
_DISPATCH = {
    "fidelity": _fidelity,
    "global": _global,
    "sensitivity": _sensitivity,
    "compare": _compare,
    "gates": _gates,
}


def diagnostic_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one diagnostic in the current (child) process and return its JSON result."""
    kind = payload.get("kind")
    handler = _DISPATCH.get(str(kind))
    if handler is None:
        raise FHEInputError(f"unknown diagnostic kind {kind!r}; expected {sorted(_DISPATCH)}")
    return handler(payload)
