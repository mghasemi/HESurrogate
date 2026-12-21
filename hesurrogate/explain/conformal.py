"""Split-conformal uncertainty for the simulated circuit.

Two constructions, both calibrated on a **held-out** plaintext calibration set that
the model did not train on:

* regression — absolute-residual intervals,
  ``q = quantile(|y - f_sim(x)|, ceil((n+1)(1-alpha))/n)``;
* classification — LAC prediction sets, ``s(x, y) = 1 - p_sim(y | x)``.

The point prediction is always the simulated circuit output, so the interval width
carries quantisation and PBS error as well as model error. It does **not** carry
decryption/rounding error from real encrypted execution: these are ``fhe="simulate"``
numbers.

Exchangeability of the calibration set with future queries is assumed. A calibration
set drawn from a different distribution breaks the coverage guarantee — for FHE this
usually shows up as rows outside the circuit's calibration bounds, which overflow
before conformity matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hesurrogate.explain._data import jsonable
from hesurrogate.explain.predictor import as_predictor

__all__ = [
    "ConformalPredictionSet",
    "ConformalRegressionInterval",
    "split_conformal_prediction_sets",
    "split_conformal_regression_interval",
]


def _quantile_level(n: int, alpha: float) -> float:
    """Finite-sample conformal level ``ceil((n+1)(1-alpha))/n`` (can exceed 1)."""
    return math.ceil((n + 1) * (1.0 - alpha)) / n


def _validate(alpha: float, n: int) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha!r}")
    if n < 1:
        raise ValueError("a conformal calibration set needs at least one row")


def _lac_inside(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """LAC membership, with the argmax always kept so sets are non-empty."""
    if np.isfinite(threshold):
        inside = probabilities >= (1.0 - threshold) - 1e-12
    else:
        inside = np.ones_like(probabilities, dtype=bool)
    inside[np.arange(probabilities.shape[0]), probabilities.argmax(axis=1)] = True
    return inside


@dataclass
class ConformalRegressionInterval:
    """Split-conformal absolute-residual interval around a simulated prediction.

    Attributes:
        alpha: Miscoverage level (``0.1`` → 90 % intervals).
        n_calibration: Calibration rows.
        q_level: Finite-sample quantile level.
        quantile: Residual quantile used as the half-width (``inf`` when the
            calibration set is too small to certify the level).
        residuals: Calibration absolute residuals, sorted.
        mode: Execution mode of the predictions.
        empirical_coverage: Coverage on the calibration rows themselves (in-sample;
            the guarantee is marginal on future draws, not this number).
    """

    alpha: float
    n_calibration: int
    q_level: float
    quantile: float
    residuals: list[float]
    mode: str
    empirical_coverage: float

    def interval(self, model: Any, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Lower/upper bounds for raw client-side features ``X``."""
        predictor = as_predictor(model)
        centre = predictor.predict(X).astype(float)
        return centre - self.quantile, centre + self.quantile

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self) -> str:
        width = "infinite" if not np.isfinite(self.quantile) else f"{2 * self.quantile:.6g}"
        return "\n".join(
            [
                f"Split conformal {100 * (1 - self.alpha):.0f}% intervals "
                f"(mode `{self.mode}`)",
                "",
                f"* calibration rows: {self.n_calibration}",
                f"* quantile level: {self.q_level:.6g}",
                f"* residual quantile (half-width): {self.quantile:.6g}",
                f"* nominal width: {width}",
                f"* in-sample coverage: {self.empirical_coverage:.4f}",
            ]
        )


@dataclass
class ConformalPredictionSet:
    """Split-conformal LAC prediction sets for a classifier.

    Attributes:
        alpha: Miscoverage level.
        n_calibration: Calibration rows.
        q_level: Finite-sample quantile level.
        threshold: Nonconformity threshold ``1 - p`` (``inf`` when the calibration
            set cannot certify the level).
        classes: Class labels in ``predict_proba`` column order.
        mode: Execution mode of the probabilities.
        empirical_coverage: Fraction of calibration targets inside their own set.
        mean_size: Mean calibration set size.
    """

    alpha: float
    n_calibration: int
    q_level: float
    threshold: float
    classes: list[Any]
    mode: str
    empirical_coverage: float
    mean_size: float

    def sets(self, model: Any, X: Any) -> list[list[Any]]:
        """Prediction set (list of labels) for every row of ``X``.

        The argmax label is always included, so a set is never empty; that can only
        increase coverage, never reduce it.
        """
        predictor = as_predictor(model)
        proba = predictor.predict_proba(X)
        inside = _lac_inside(proba, self.threshold)
        return [
            [self.classes[column] for column in range(proba.shape[1]) if inside[row, column]]
            for row in range(proba.shape[0])
        ]

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self) -> str:
        return "\n".join(
            [
                f"Split conformal {100 * (1 - self.alpha):.0f}% prediction sets "
                f"(mode `{self.mode}`)",
                "",
                f"* calibration rows: {self.n_calibration}",
                f"* quantile level: {self.q_level:.6g}",
                f"* nonconformity threshold: {self.threshold:.6g}",
                f"* in-sample coverage: {self.empirical_coverage:.4f}",
                f"* mean set size: {self.mean_size:.3f} of {len(self.classes)} classes",
            ]
        )


def split_conformal_regression_interval(
    model: Any,
    X_calibration: Any,
    y_calibration: Any,
    *,
    alpha: float = 0.1,
    task: str | None = None,
) -> ConformalRegressionInterval:
    """Calibrate absolute-residual conformal intervals on simulated predictions.

    Args:
        model: Fitted, compiled pipeline / predictor / bundle.
        X_calibration: Raw client-side calibration features.
        y_calibration: Targets for those rows, unseen during fitting.
        alpha: Miscoverage level.
        task: Optional task override.

    Returns:
        A :class:`ConformalRegressionInterval`; call ``interval(model, X)`` for bounds.

    Raises:
        ValueError: For a regressor mismatch, invalid ``alpha`` or empty calibration.
    """
    predictor = as_predictor(model, task=task)
    if predictor.task != "regressor":
        raise ValueError(
            "Regression intervals need a regressor; for a classifier use "
            "split_conformal_prediction_sets."
        )
    y = np.asarray(y_calibration, dtype=float).ravel()
    _validate(alpha, y.size)
    predictions = predictor.predict(X_calibration).astype(float).ravel()
    if predictions.size != y.size:
        raise ValueError("X_calibration and y_calibration disagree on the row count.")
    residuals = np.sort(np.abs(y - predictions))
    level = _quantile_level(y.size, alpha)
    if level > 1.0:
        quantile = float("inf")
    else:
        quantile = float(np.quantile(residuals, level, method="higher"))
    coverage = float(np.mean(residuals <= quantile)) if np.isfinite(quantile) else 1.0
    return ConformalRegressionInterval(
        alpha=float(alpha),
        n_calibration=int(y.size),
        q_level=float(level),
        quantile=quantile,
        residuals=[float(value) for value in residuals],
        mode=predictor.mode,
        empirical_coverage=coverage,
    )


def split_conformal_prediction_sets(
    model: Any,
    X_calibration: Any,
    y_calibration: Any,
    *,
    alpha: float = 0.1,
    task: str | None = None,
) -> ConformalPredictionSet:
    """Calibrate LAC conformal prediction sets on simulated probabilities.

    Args:
        model: Fitted, compiled pipeline / predictor / bundle (classifier).
        X_calibration: Raw client-side calibration features.
        y_calibration: True labels for those rows.
        alpha: Miscoverage level.
        task: Optional task override.

    Returns:
        A :class:`ConformalPredictionSet`; call ``sets(model, X)`` for labels.

    Raises:
        ValueError: For a regressor, an unknown label, or invalid ``alpha``.
    """
    predictor = as_predictor(model, task=task)
    if predictor.task != "classifier":
        raise ValueError(
            "Prediction sets need a classifier; for a regressor use "
            "split_conformal_regression_interval."
        )
    y = np.asarray(y_calibration).ravel()
    _validate(alpha, y.size)
    classes = list(predictor.classes_ if predictor.classes_ is not None else [])
    if not classes:
        raise ValueError("the classifier exposes no classes_; cannot build prediction sets.")
    proba = predictor.predict_proba(X_calibration)
    positions = {label: index for index, label in enumerate(classes)}
    try:
        truth = np.asarray([positions[label] for label in y], dtype=int)
    except KeyError as exc:
        raise ValueError(f"calibration label {exc.args[0]!r} is not in classes_.") from exc
    scores = np.sort(1.0 - proba[np.arange(y.size), truth])
    level = _quantile_level(y.size, alpha)
    threshold = float("inf") if level > 1.0 else float(
        np.quantile(scores, level, method="higher")
    )
    inside = _lac_inside(proba, threshold)
    return ConformalPredictionSet(
        alpha=float(alpha),
        n_calibration=int(y.size),
        q_level=float(level),
        threshold=threshold,
        classes=classes,
        mode=predictor.mode,
        empirical_coverage=float(np.mean(inside[np.arange(y.size), truth])),
        mean_size=float(inside.sum(axis=1).mean()),
    )
