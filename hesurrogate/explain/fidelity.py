"""Clear-vs-FHE fidelity: what quantisation and PBS noise did to the model.

This is the honest bridge between the claims the rest of the library keeps apart:

* ``float`` — the unquantised estimator (``sklearn_model`` for concrete-ml wrappers,
  the float module for the neural adapters);
* ``simulate`` — the quantised circuit replayed by the Virtual Library.

The report measures how far the circuit's decision boundary moved from the float
model. It does **not** compare against ``execute``: that needs keygen and encrypted
latency, so it belongs to the Phase 3 release gate and the nightly tier.

What cannot be separated here: simulation folds *quantisation loss* and *PBS noise*
into one number. Splitting them would need a build with quantised inputs and no
bootstrapping, which Concrete does not expose as a knob.

Note the two different "clear" paths, which this module keeps apart: Concrete's
``fhe="disable"`` still executes the **quantised** graph (``predict_clear``), while
``predict_float`` runs the genuine float model. Comparing against the former would
report a fidelity of 1.0 by construction.

Boundary: the client preprocessor is plaintext in every mode; only the terminal
estimator is quantised. Every metric is computed on raw client-side features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score

from hesurrogate.explain._data import feature_names, jsonable
from hesurrogate.explain.predictor import SimulationPredictor, as_predictor

__all__ = ["FHEFidelityReport", "circuit_statistics", "fhe_fidelity_report"]

#: Circuit counters keyed by ``LweSecretKeyParam`` objects, not JSON-safe.
_OBJECT_COUNTER = ("per_parameter", "per_tag")


def circuit_statistics(model: Any) -> dict[str, Any]:
    """JSON-safe counters read from the **compiled** ``concrete.fhe.Circuit``.

    The traced op-graph has no PBS node at all; these numbers exist only after
    lowering. ``source`` records which object they came from.

    Args:
        model: Fitted, compiled pipeline / predictor / bundle.

    Returns:
        Scalar counters plus ``maximum_integer_bit_width``,
        ``programmable_bootstrap_count``, ``key_switch_count`` and ``complexity``.
        Empty when nothing is compiled.
    """
    pipeline = getattr(as_predictor(model), "pipeline", None)
    estimator = getattr(pipeline, "fhe_estimator", None)
    circuit = getattr(estimator, "fhe_circuit", None) or getattr(pipeline, "fhe_circuit_", None)
    if circuit is None:
        return {}
    statistics = dict(getattr(circuit, "statistics", {}) or {})
    scalars = {
        key: value
        for key, value in statistics.items()
        if not any(token in key for token in _OBJECT_COUNTER)
    }
    return {
        "source": "compiled concrete.fhe.Circuit (after lowering, not the traced op-graph)",
        "statistics": {
            key: (int(value) if isinstance(value, (int, np.integer)) else float(value))
            if isinstance(value, (int, float, np.integer, np.floating))
            else str(value)
            for key, value in scalars.items()
        },
        "maximum_integer_bit_width": int(circuit.graph.maximum_integer_bit_width()),
        "programmable_bootstrap_count": int(circuit.programmable_bootstrap_count),
        "key_switch_count": int(circuit.key_switch_count),
        "complexity": float(circuit.complexity),
    }


def _expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, n_bins: int
) -> float:
    """Top-label ECE with equal-width confidence bins."""
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=False):
        inside = (confidence > lower) & (confidence <= upper)
        if not inside.any():
            continue
        error += float(inside.mean()) * abs(
            float(correct[inside].mean()) - float(confidence[inside].mean())
        )
    return error


def _delta_summary(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    delta = right.astype(float) - left.astype(float)
    return {
        "mean_signed_delta": float(delta.mean()),
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "max_abs": float(np.max(np.abs(delta))),
    }


@dataclass
class FHEFidelityReport:
    """Commit-able summary of how far the simulated circuit moved from float.

    Attributes:
        task: ``"classifier"`` or ``"regressor"``.
        estimator: Terminal estimator class name.
        n_rows: Rows compared.
        reference: Which plaintext model the circuit is compared against —
            ``"float (unquantised)"`` normally, or ``"quantised, FHE disabled"``
            when the terminal step exposes no float path.
        predictions: For classifiers, agreement rate and disagreement count; for
            regressors, ``relative_mae``/``relative_max_abs`` (scaled by the
            reference spread). Both carry the mean/RMSE/max absolute Δ of the simulated vs
            reference outputs.
        classification: Probability/ECE/label-distribution metrics (classifiers).
        regression: Target-level error of both modes (regressors, when ``y`` given).
        fhe: ``fhe_summary()`` plus :func:`circuit_statistics`.
        calibration_inputset: Rows, fingerprint and transformed bounds used at compile.
        limitations: Statements that must travel with the numbers.
        not_applicable: Diagnostics skipped by design, with the reason.
        mode: The mode the FHE column refers to (always ``"simulate"`` here).
    """

    task: str
    estimator: str
    n_rows: int
    predictions: dict[str, Any]
    classification: dict[str, Any] | None
    regression: dict[str, Any] | None
    fhe: dict[str, Any]
    calibration_inputset: dict[str, Any]
    reference: str = "float (unquantised)"
    limitations: list[str] = field(default_factory=list)
    not_applicable: list[str] = field(default_factory=list)
    mode: str = "simulate"

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self) -> str:
        lines = [
            f"Clear vs simulated fidelity — {self.estimator}, {self.n_rows} rows",
            "",
            f"Reference: `{self.reference}` · FHE column: `fhe=\"simulate\"`",
            "",
            "| metric | value |",
            "| :--- | ---: |",
        ]
        if "agreement" in self.predictions:
            lines += [
                f"| prediction agreement | {self.predictions['agreement']:.4f} |",
                f"| disagreements | {self.predictions['n_disagreements']} |",
            ]
        else:
            lines.append(
                f"| relative |Δ| mean / max | {self.predictions['relative_mae']:.6g} / "
                f"{self.predictions['relative_max_abs']:.6g} |"
            )
        lines.append(
            f"| mean / RMSE / max abs Δ | {self.predictions['mae']:.6g} / "
            f"{self.predictions['rmse']:.6g} / {self.predictions['max_abs']:.6g} |"
        )
        if self.classification:
            for key in (
                "mean_abs_probability_delta",
                "max_abs_probability_delta",
                "ece_reference",
                "ece_simulated",
                "calibration_drift",
                "label_distribution_tv",
                "accuracy_reference",
                "accuracy_simulated",
                "accuracy_drop",
            ):
                if key in self.classification:
                    lines.append(f"| {key} | {self.classification[key]:.6g} |")
        if self.regression:
            for key, value in self.regression.items():
                lines.append(f"| {key} | {float(value):.6g} |")
        lines += ["", "**Limitations**", ""]
        lines += [f"* {item}" for item in self.limitations]
        if self.not_applicable:
            lines += ["", "**Not applicable (by design)**", ""]
            lines += [f"* {item}" for item in self.not_applicable]
        return "\n".join(lines)


def _limitations(reference_representation: str) -> list[str]:
    notes = [
        "The FHE column is fhe=\"simulate\": the quantised circuit replayed by the "
        "concrete Virtual Library. Nothing was encrypted and no keys were generated.",
        "Simulation folds quantisation loss and PBS noise into one number; Concrete "
        "exposes no quantise-without-bootstrap build to separate them.",
        "Agreement is a property of this reference set. Rows outside the calibration "
        "inputset bounds can overflow the quantised inputs, and no fidelity number "
        "covers them.",
        "No timing or latency claim is made: PBS counts come from the compiled circuit, "
        "wall-clock cost depends on the key and the machine.",
    ]
    if reference_representation != "raw features":
        notes.append(
            "concrete-ml fits tree estimators on quantised inputs, so this reference is "
            "the stored float model on the circuit's snapped inputs: input quantisation "
            "is already inside the model and does not appear as a delta."
        )
    return notes


def fhe_fidelity_report(
    model: Any,
    X: Any,
    y: Any = None,
    *,
    n_bins: int = 10,
    task: str | None = None,
) -> FHEFidelityReport:
    """Compare the float model and the simulated circuit on the same rows.

    Args:
        model: Fitted, compiled pipeline / predictor / bundle.
        X: Raw client-side features.
        y: Optional targets; without them the target-level metrics are listed as
            not applicable instead of being silently omitted.
        n_bins: Equal-width confidence bins for ECE.
        task: Optional task override.

    Returns:
        A :class:`FHEFidelityReport` (JSON-safe via ``to_dict``).

    Raises:
        RuntimeError: If the pipeline has no compiled circuit — simulation replays
            the circuit, so there is nothing to compare yet.
    """
    simulated = as_predictor(model, task=task)
    pipeline = simulated.pipeline
    if not simulated.is_compiled:
        raise RuntimeError(
            "The fidelity report compares plaintext and simulated predictions, and "
            "concrete-ml 1.9 simulation replays the compiled circuit. Compile first: "
            "pipeline.compile(X_calibration)."
        )
    y_array = None if y is None else np.asarray(y).ravel()
    if y_array is not None and y_array.size != len(X):
        raise ValueError("X and y disagree on the row count.")

    not_applicable: list[str] = []
    representation = "raw features"
    reference = SimulationPredictor(pipeline, mode="float", task=simulated.task)
    try:
        reference_pred = reference.predict(X)
        reference_proba = (
            reference.predict_proba(X) if simulated.task == "classifier" else None
        )
        representation = pipeline.float_representation(X)
        reference_label = f"float (unquantised, {representation})"
    except AttributeError as error:
        # An estimator without a float path: fall back to the quantised graph in the
        # clear and say so — a fidelity of 1.0 here means "no FHE", not "no loss".
        reference = SimulationPredictor(pipeline, mode="clear", task=simulated.task)
        reference_pred = reference.predict(X)
        reference_proba = (
            reference.predict_proba(X) if simulated.task == "classifier" else None
        )
        reference_label = "quantised, FHE disabled"
        representation = "quantised (no float path)"
        not_applicable.append(
            f"No unquantised float path is exposed ({error}); the reference column is "
            "the quantised graph with FHE disabled, so agreement near 1.0 says only "
            "that FHE did not change the outputs."
        )

    simulated_pred = simulated.predict(X)
    deltas = _delta_summary(reference_pred.astype(float), simulated_pred.astype(float))
    if simulated.task == "classifier":
        predictions: dict[str, Any] = {
            "agreement": float(np.mean(reference_pred == simulated_pred)),
            "n_disagreements": int(np.sum(reference_pred != simulated_pred)),
            **deltas,
        }
    else:
        # Exact equality of continuous outputs is 0 almost surely and would read as
        # total failure; scale the deltas by the reference prediction spread instead.
        spread = float(np.std(reference_pred.astype(float))) or 1.0
        predictions = {
            "relative_mae": deltas["mae"] / spread,
            "relative_max_abs": deltas["max_abs"] / spread,
            **deltas,
        }

    classification: dict[str, Any] | None = None
    regression: dict[str, Any] | None = None
    if simulated.task == "classifier":
        simulated_proba = simulated.predict_proba(X)
        probability_delta = np.abs(simulated_proba - reference_proba)
        classes = simulated.classes_
        labels = np.asarray(list(classes)) if classes is not None else None
        reference_counts = np.asarray(
            [(reference_pred == label).sum() for label in labels]
            if labels is not None
            else [len(reference_pred)]
        )
        simulated_counts = np.asarray(
            [(simulated_pred == label).sum() for label in labels]
            if labels is not None
            else [len(simulated_pred)]
        )
        classification = {
            "mean_abs_probability_delta": float(probability_delta.mean()),
            "max_abs_probability_delta": float(probability_delta.max()),
            "label_distribution_tv": float(
                0.5 * np.abs(reference_counts - simulated_counts).sum() / len(X)
            ),
        }
        if y_array is not None and labels is not None:
            positions = {label: index for index, label in enumerate(list(labels))}
            try:
                truth = np.asarray([positions[label] for label in y_array], dtype=int)
            except KeyError as exc:
                raise ValueError(f"label {exc.args[0]!r} is not in classes_.") from exc
            ece_reference = _expected_calibration_error(truth, reference_proba, n_bins)
            ece_simulated = _expected_calibration_error(truth, simulated_proba, n_bins)
            classification.update(
                {
                    "ece_reference": ece_reference,
                    "ece_simulated": ece_simulated,
                    "calibration_drift": abs(ece_simulated - ece_reference),
                    "accuracy_reference": float(accuracy_score(y_array, reference_pred)),
                    "accuracy_simulated": float(accuracy_score(y_array, simulated_pred)),
                }
            )
            classification["accuracy_drop"] = (
                classification["accuracy_simulated"] - classification["accuracy_reference"]
            )
        else:
            not_applicable.append(
                "ECE and accuracy need targets on the same rows as the features."
            )
    else:
        if y_array is not None:
            regression = {
                "mae_reference": float(mean_absolute_error(y_array, reference_pred)),
                "mae_simulated": float(mean_absolute_error(y_array, simulated_pred)),
                "rmse_reference": float(np.sqrt(mean_squared_error(y_array, reference_pred))),
                "rmse_simulated": float(np.sqrt(mean_squared_error(y_array, simulated_pred))),
                "r2_reference": float(r2_score(y_array, reference_pred)),
                "r2_simulated": float(r2_score(y_array, simulated_pred)),
            }
            regression["mae_shift"] = regression["mae_simulated"] - regression["mae_reference"]
            regression["r2_shift"] = regression["r2_simulated"] - regression["r2_reference"]
        else:
            not_applicable.append(
                "Target-level regression error needs y; the prediction deltas above do not."
            )
        not_applicable.append(
            "Calibration drift (ECE) is a classification diagnostic; a regressor has no "
            "class probabilities to calibrate."
        )

    summary = simulated.fhe_summary()
    transformed_reference = np.asarray(pipeline.calibration_inputset(X), dtype=float)
    fitted = getattr(pipeline, "fhe_inputset_summary_", {}) or {}
    calibration_inputset = {
        "n_rows": int(getattr(pipeline, "calibration_n_rows_", transformed_reference.shape[0])),
        "fingerprint": getattr(pipeline, "calibration_fingerprint_", None),
        "fit_inputset_bounds": {"min": fitted.get("min"), "max": fitted.get("max")},
        "transformed_reference_bounds": {
            "min": transformed_reference.min(axis=0).tolist(),
            "max": transformed_reference.max(axis=0).tolist(),
        },
        "reference_rows_checked": int(len(X)),
        "feature_names": feature_names(X, np.shape(X)[1]),
    }
    return FHEFidelityReport(
        task=simulated.task,
        estimator=type(pipeline.fhe_estimator).__name__,
        n_rows=int(len(X)),
        predictions=predictions,
        classification=classification,
        regression=regression,
        fhe={"summary": summary, "circuit": circuit_statistics(pipeline)},
        calibration_inputset=calibration_inputset,
        reference=reference_label,
        limitations=_limitations(representation),
        not_applicable=not_applicable,
        mode=simulated.mode,
    )
