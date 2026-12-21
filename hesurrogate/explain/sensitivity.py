"""SALib-backed global sensitivity of the simulated circuit output.

Sobol (total-order) and Morris (elementary effects) indices come from SALib. The
moment-independent δ index is computed here from the same estimator SALib uses
(Borgonovo 2007; Plischke, Borgonovo & Smith 2013, eqn 26), because SALib 1.5.1's
``delta.analyze`` calls ``np.trapezoid``, which the pinned ``numpy==1.26.4`` does not
provide — ``AttributeError: module 'numpy' has no attribute 'trapezoid'``. A test pins
that failure so the local estimator is not silently swapped back.

The sampler must stay inside the calibration inputset range: a draw outside the
bounds the circuit was compiled for overflows the quantised input. Bounds therefore
default to the observed min/max, not a widened plus/minus margin.

Boundary: outputs are simulated circuit responses on raw client-side features.
``SALib`` is an optional extra and is imported inside the function that needs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hesurrogate.explain._data import feature_names, jsonable, resolve_feature
from hesurrogate.explain.predictor import SimulationPredictor, as_predictor

__all__ = ["SensitivityResult", "sensitivity_indices"]

_METHODS = ("sobol", "morris", "delta")
_DELTA_NOTE = (
    "δ is computed by a local implementation of Plischke et al. (2013) eqn 26: SALib "
    "1.5.1's delta.analyze calls np.trapezoid, absent from the pinned numpy 1.26.4."
)
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _require_salib() -> None:
    try:  # pragma: no cover - the failure path is covered by a test
        import SALib  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "Global sensitivity analysis requires SALib. Install the optional extra with "
            "`pip install hesurrogate[extras]` (SALib>=1.4.7)."
        ) from exc


@dataclass
class SensitivityResult:
    """Global sensitivity indices of the simulated response.

    Attributes:
        method: ``"sobol"``, ``"morris"`` or ``"delta"``.
        names: Feature names, in index order.
        indices: Method-specific indices, each a list aligned with ``names``.
        mode: Execution mode of the predictions.
        response: ``"prediction"`` or ``"probability[<class column>]"``.
        bounds: Sampling bounds per feature.
        n_evaluations: Number of (simulated) model evaluations performed.
        notes: Estimator notes, including the standard error columns when reported.
    """

    method: str
    names: list[str]
    indices: dict[str, list[float]]
    mode: str
    response: str
    bounds: list[list[float]]
    n_evaluations: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self) -> str:
        columns = list(self.indices)
        lines = [
            f"{self.method} indices of {self.response} (mode `{self.mode}`, "
            f"{self.n_evaluations} evaluations)",
            "",
            "| feature | " + " | ".join(columns) + " |",
            "| :--- | " + " | ".join("---:" for _ in columns) + " |",
        ]
        for position, name in enumerate(self.names):
            values = " | ".join(f"{self.indices[key][position]:.6g}" for key in columns)
            lines.append(f"| `{name}` | {values} |")
        if self.notes:
            lines += ["", *[f"* {note}" for note in self.notes]]
        return "\n".join(lines)


def _response_setup(predictor: SimulationPredictor) -> tuple[int | None, str]:
    """Classifier probabilities when available, else labels/predictions."""
    if predictor.task == "classifier" and hasattr(
        predictor.pipeline.fhe_estimator, "predict_proba"
    ):
        return 1, "probability[class column 1]"
    return None, "prediction" if predictor.task == "regressor" else "label"


def _bounds(X: Any, names: list[str], margin: float) -> list[list[float]]:
    columns = np.asarray(X, dtype=float)
    spread = np.ptp(columns, axis=0)
    lows = columns.min(axis=0) - margin * spread
    highs = columns.max(axis=0) + margin * spread
    return [[float(low), float(high)] for low, high in zip(lows, highs, strict=True)]


def _delta_indices(
    Xs: np.ndarray, Y: np.ndarray, *, num_resamples: int, rng: np.random.Generator
) -> tuple[list[float], list[float], list[str]]:
    """Moment-independent δ and a bootstrap standard error, per factor."""
    from scipy.stats import gaussian_kde, norm, rankdata

    if np.ptp(Y) == 0.0:
        zeros = [0.0] * Xs.shape[1]
        return zeros, zeros, ["the simulated response is constant: every δ is 0"]

    grid = np.linspace(float(Y.min()), float(Y.max()), 100)

    def estimate(output: np.ndarray, factor: np.ndarray) -> float:
        total = output.size
        classes = int(np.clip(round(total**0.4), 4, 16))
        edges = np.linspace(0, total, classes + 1)
        unconditional = gaussian_kde(output, bw_method="silverman")(grid)
        ranks = rankdata(factor, method="ordinal")
        delta = 0.0
        for lower, upper in zip(edges[:-1], edges[1:], strict=False):
            inside = np.flatnonzero((ranks > lower) & (ranks <= upper))
            if inside.size == 0:
                continue
            subset = output[inside]
            if inside.size >= 3 and np.ptp(subset) != 0.0:
                conditional = gaussian_kde(subset, bw_method="silverman")(grid)
                distance = np.abs(unconditional - conditional)
            else:
                distance = np.abs(unconditional)
            delta += inside.size / (2.0 * total) * float(_trapezoid(distance, grid))
        return delta

    values: list[float] = []
    errors: list[float] = []
    for position in range(Xs.shape[1]):
        factor = Xs[:, position]
        point = estimate(Y, factor)
        draws = np.empty(int(num_resamples), dtype=float)
        for repeat in range(int(num_resamples)):
            index = rng.integers(0, Y.size, size=Y.size)
            draws[repeat] = estimate(Y[index], factor[index])
        values.append(float(point))
        errors.append(
            float(norm.ppf(0.975) * draws.std(ddof=1)) if draws.size > 1 else 0.0
        )
    return values, errors, []


def sensitivity_indices(
    model: Any,
    X: Any,
    *,
    method: str = "sobol",
    n_samples: int = 256,
    num_levels: int = 6,
    num_resamples: int = 8,
    margin: float = 0.0,
    features: Any = None,
    proba_class: int | None = 1,
    random_state: int = 0,
    task: str | None = None,
    bounds: list[list[float]] | None = None,
) -> SensitivityResult:
    """Global sensitivity indices of the simulated circuit output.

    Args:
        model: Fitted pipeline / predictor / bundle (``fhe="simulate"``).
        X: Raw client-side reference features (their range defines the sampler).
        method: ``"sobol"`` (S1/ST), ``"morris"`` (mu_star/sigma) or ``"delta"``.
        n_samples: SALib base sample size (Sobol evaluations are
            ``n_samples * (d + 2)``; Morris uses ``n_samples`` trajectories).
        num_levels: Morris grid levels.
        num_resamples: Bootstrap resamples for δ confidence.
        margin: Optional relative widening of the sampled range (0.0 = observed
            min/max, the only range the circuit's quantisation is valid on).
        features: Names/indices to analyse; default every column.
        proba_class: Class column for classifiers; ``None`` for labels.
        random_state: Seed for every SALib sampler and the bootstrap.
        task: Optional task override.
        bounds: Explicit ``[[low, high], ...]`` sampling bounds (overrides ``margin``).

    Returns:
        A :class:`SensitivityResult` with JSON-safe indices.

    Raises:
        ImportError: If SALib is not installed (names the ``extras`` extra).
        ValueError: On an unknown method or fewer than two features.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}; got {method!r}")
    _require_salib()
    predictor = as_predictor(model, task=task)
    names = feature_names(X, np.shape(X)[1])
    matrix = np.asarray(X, dtype=float)
    if features is None:
        selected = list(range(matrix.shape[1]))
    elif isinstance(features, (str, int, np.integer)):
        selected = [resolve_feature(features, names)]
    else:
        selected = [resolve_feature(feature, names) for feature in features]
    if len(selected) < 2:
        raise ValueError("Global sensitivity needs at least two features.")

    varying = matrix[:, selected]
    bounds = bounds or _bounds(varying, names, margin)
    problem = {
        "num_vars": len(selected),
        "names": [names[index] for index in selected],
        "bounds": bounds,
    }
    # The circuit consumes the whole feature vector, so the factors that are not
    # being varied are pinned at their observed median (a conditional analysis).
    anchors = np.median(matrix, axis=0)

    def expand(samples: np.ndarray) -> np.ndarray:
        full = np.tile(anchors, (samples.shape[0], 1))
        full[:, selected] = samples
        return full

    proba, response = _response_setup(predictor)
    if proba is not None:
        proba = proba_class
        response = (
            "prediction" if proba is None and predictor.task == "regressor"
            else f"probability[class column {proba}]" if proba is not None
            else "label"
        )
    rng = np.random.default_rng(random_state)

    def outputs(samples: np.ndarray) -> np.ndarray:
        values = predictor.response(expand(samples), proba_class=proba)
        if values.dtype.kind in "iu":  # labels: SALib wants a float vector
            values = values.astype(float)
        return values

    notes: list[str] = []
    indices: dict[str, list[float]] = {}
    if method == "sobol":
        from SALib.analyze import sobol
        from SALib.sample import sobol as sobol_sample

        samples = sobol_sample.sample(
            problem, int(n_samples), calc_second_order=False, seed=random_state
        )
        analysis = sobol.analyze(
            problem, outputs(samples), calc_second_order=False, seed=random_state
        )
        indices = {
            "S1": [float(value) for value in analysis["S1"]],
            "ST": [float(value) for value in analysis["ST"]],
            "S1_conf": [float(value) for value in analysis["S1_conf"]],
            "ST_conf": [float(value) for value in analysis["ST_conf"]],
        }
        notes.append("Sobol indices use first-order sampling (no S2); ST is total-order.")
    elif method == "morris":
        from SALib.analyze import morris as morris_analyze
        from SALib.sample import morris as morris_sample

        samples = morris_sample.sample(
            problem, int(n_samples), num_levels=int(num_levels), seed=random_state
        )
        analysis = morris_analyze.analyze(
            problem, samples, outputs(samples), num_levels=int(num_levels), seed=random_state
        )
        indices = {
            "mu_star": [float(value) for value in analysis["mu_star"]],
            "sigma": [float(value) for value in analysis["sigma"]],
            "mu_star_conf": [float(value) for value in analysis["mu_star_conf"]],
        }
        notes.append("Morris mu_star is the mean absolute elementary effect.")
    else:
        from SALib.sample import latin

        samples = latin.sample(problem, int(n_samples), seed=random_state)
        values, errors, extra_notes = _delta_indices(
            samples, outputs(samples), num_resamples=int(num_resamples), rng=rng
        )
        indices = {"delta": values, "delta_conf": errors}
        notes.append(_DELTA_NOTE)
        notes += extra_notes

    return SensitivityResult(
        method=method,
        names=problem["names"],
        indices=indices,
        mode=predictor.mode,
        response=response,
        bounds=[[float(low), float(high)] for low, high in bounds],
        n_evaluations=int(len(samples)),
        notes=notes,
    )
