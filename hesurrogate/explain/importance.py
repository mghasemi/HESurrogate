"""Permutation importance, partial dependence and row-level explanations.

Every function asks a :class:`~hesurrogate.explain.predictor.SimulationPredictor`
for its output, so the numbers describe the **quantised** circuit boundary
(``fhe="simulate"``) rather than the float model. Each result records the mode that
produced it; a report that mixes modes without saying so would be misleading.

Boundary: the reference matrix is raw client-side data. The plaintext preprocessor
runs on the client, so permuting a raw feature and re-predicting is exactly what a
client would observe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import get_scorer

from hesurrogate.explain._data import (
    column_values,
    feature_names,
    jsonable,
    n_rows,
    permute_column,
    resolve_feature,
    set_column,
    subsample_rows,
    take_rows,
)
from hesurrogate.explain.predictor import SimulationPredictor, as_predictor

__all__ = [
    "LocalExplanation",
    "PartialDependence",
    "PermutationImportance",
    "local_explanations",
    "partial_dependence",
    "permutation_importance",
]

_DEFAULT_SCORING = {"classifier": "accuracy", "regressor": "r2"}


def _check_scoring(task: str, scoring: str | None) -> tuple[Any, str]:
    name = scoring or _DEFAULT_SCORING[task]
    return get_scorer(name), name


@dataclass
class PermutationImportance:
    """Baseline score minus the score after shuffling one feature.

    Attributes:
        rows: ``[{feature, importance_mean, importance_std, importance_samples}]``
            sorted by mean importance, descending.
        baseline_score: Score of the unshuffled reference set, in ``mode``.
        scoring: scikit-learn scorer name used.
        mode: Execution mode that produced every score (``"simulate"`` normally).
        task: ``"classifier"`` or ``"regressor"``.
        n_rows: Reference rows actually scored (after ``max_samples``).
        n_repeats: Shuffles per feature.
    """

    rows: list[dict[str, Any]]
    baseline_score: float
    scoring: str
    mode: str
    task: str
    n_rows: int
    n_repeats: int
    reference_rows: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self, top_n: int | None = None) -> str:
        rows = self.rows if top_n is None else self.rows[:top_n]
        lines = [
            f"Baseline {self.scoring} = {self.baseline_score:.6g} "
            f"({self.n_rows} rows, mode `{self.mode}`)",
            "",
            "| feature | importance (mean) | std |",
            "| :--- | ---: | ---: |",
        ]
        lines += [
            f"| `{row['feature']}` | {row['importance_mean']:.6g} | {row['importance_std']:.6g} |"
            for row in rows
        ]
        return "\n".join(lines)


def permutation_importance(
    model: Any,
    X: Any,
    y: Any,
    *,
    scoring: str | None = None,
    n_repeats: int = 5,
    features: Any = None,
    random_state: int = 0,
    max_samples: int | None = None,
    max_features: int = 64,
    task: str | None = None,
) -> PermutationImportance:
    """Model-agnostic permutation importance on simulated predictions.

    Importance is ``baseline − permuted`` for the chosen scorer; it describes this
    fitted circuit on this reference set, not a causal effect.

    Args:
        model: Fitted ``SplitFHEPipeline`` (compiled), :class:`SimulationPredictor`
            or bundle. Predictions come from ``fhe="simulate"``.
        X: Raw client-side reference features (array or frame).
        y: Reference targets.
        scoring: scikit-learn scorer name; defaults to ``accuracy`` for classifiers
            and ``r2`` for regressors.
        n_repeats: Shuffles per feature.
        features: Names or positional indices to test; default all up to
            ``max_features``.
        random_state: Seed for the row subsample and the shuffles.
        max_samples: Optional row cap (deterministic subsample).
        max_features: Refuse to rank more features than this without an explicit
            selection, rather than silently truncating.
        task: Optional classifier/regressor override.

    Returns:
        A :class:`PermutationImportance` carrying the mode and baseline score.

    Raises:
        ValueError: On non-positive ``n_repeats``, too many features, or a
            non-finite baseline score.
    """
    predictor = as_predictor(model, task=task)
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, (int, np.integer)):
        raise ValueError("n_repeats must be a positive integer")
    if int(n_repeats) < 1:
        raise ValueError("n_repeats must be a positive integer")

    rng = np.random.default_rng(random_state)
    X_ref, row_index = subsample_rows(X, max_samples, rng)
    names = feature_names(X_ref, np.shape(X_ref)[1])
    if len(names) > max_features and features is None:
        raise ValueError(
            f"Reference data has {len(names)} features, exceeding max_features={max_features}; "
            "select features explicitly."
        )
    if features is None:
        indices = list(range(len(names)))
    elif isinstance(features, (str, int, np.integer)):
        indices = [resolve_feature(features, names)]
    else:
        indices = [resolve_feature(feature, names) for feature in features]
        if len(set(indices)) != len(indices):
            raise ValueError("features must be unique")
        if len(indices) > max_features:
            raise ValueError(f"Selected {len(indices)} features, exceeding {max_features}.")

    scorer, scoring_name = _check_scoring(predictor.task, scoring)
    y_ref = np.asarray(y)
    baseline = float(scorer(predictor, X_ref, y_ref))
    if not np.isfinite(baseline):
        raise ValueError(
            f"Baseline {scoring_name} is not finite; a permutation importance needs a "
            "reference set on which the scorer is defined."
        )

    rows: list[dict[str, Any]] = []
    for index in indices:
        drops = np.empty(int(n_repeats), dtype=float)
        for repeat in range(int(n_repeats)):
            permuted = permute_column(X_ref, index, rng)
            permuted_score = float(scorer(predictor, permuted, y_ref))
            if not np.isfinite(permuted_score):
                raise ValueError(
                    f"Permuted {scoring_name} is not finite for feature {names[index]!r}."
                )
            drops[repeat] = baseline - permuted_score
        rows.append(
            {
                "feature": names[index],
                "importance_mean": float(drops.mean()),
                "importance_std": float(drops.std(ddof=1)) if int(n_repeats) > 1 else 0.0,
                "importance_samples": [float(value) for value in drops],
            }
        )
    rows.sort(key=lambda row: row["importance_mean"], reverse=True)
    return PermutationImportance(
        rows=rows,
        baseline_score=baseline,
        scoring=scoring_name,
        mode=predictor.mode,
        task=predictor.task,
        n_rows=n_rows(X_ref),
        n_repeats=int(n_repeats),
        reference_rows=[int(index) for index in row_index],
    )


@dataclass
class PartialDependence:
    """Average (and optionally individual) response while fixing one feature.

    Attributes:
        feature: Feature name.
        grid: Grid values used, inside the observed percentile band.
        average: Mean response at each grid value.
        individual: ICE curves (one list per sampled row), or ``None``.
        response: ``"prediction"`` or ``"probability[<class>]"``.
        mode: Execution mode of the predictions.
    """

    feature: str
    grid: list[float]
    average: list[float]
    individual: list[list[float]] | None
    response: str
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self, max_rows: int = 12) -> str:
        step = max(1, len(self.grid) // max_rows)
        picked = list(range(0, len(self.grid), step))
        lines = [
            f"`{self.feature}` — {self.response}, mode `{self.mode}`, "
            f"{len(self.grid)} grid points on [{self.grid[0]:.6g}, {self.grid[-1]:.6g}]",
            "",
            "| value | mean response |",
            "| ---: | ---: |",
        ]
        lines += [f"| {self.grid[i]:.6g} | {self.average[i]:.6g} |" for i in picked]
        return "\n".join(lines)


def _response_label(predictor: SimulationPredictor, proba_class: int | None) -> str:
    if predictor.task == "classifier" and proba_class is not None:
        return f"probability[class column {proba_class}]"
    return "prediction"


def partial_dependence(
    model: Any,
    X: Any,
    feature: str | int,
    *,
    grid_resolution: int = 25,
    kind: str = "average",
    ice_samples: int | None = None,
    percentiles: tuple[float, float] = (0.05, 0.95),
    proba_class: int | None = 1,
    random_state: int = 0,
    task: str | None = None,
) -> PartialDependence:
    """Partial dependence (and optionally ICE) of the simulated response.

    The grid spans the observed ``percentiles`` band rather than min/max: a
    partial-dependence value extrapolated past the data describes a region the
    circuit was never calibrated on, where quantisation bounds do not hold.

    Args:
        model: Fitted pipeline / predictor / bundle.
        X: Raw client-side features.
        feature: Name or positional index.
        grid_resolution: Number of grid values.
        kind: ``"average"`` or ``"both"`` (average + ICE).
        ice_samples: Rows drawn for ICE curves (``kind="both"``); default 50.
        percentiles: ``(low, high)`` quantile band for the grid.
        proba_class: Class column for classifiers; ``None`` for labels.
        random_state: Seed for the ICE row sample.
        task: Optional task override.

    Returns:
        A :class:`PartialDependence` result.
    """
    if kind not in {"average", "both"}:
        raise ValueError("kind must be 'average' or 'both'")
    if int(grid_resolution) < 2:
        raise ValueError("grid_resolution must be at least 2")
    low, high = percentiles
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 1")

    predictor = as_predictor(model, task=task)
    names = feature_names(X, np.shape(X)[1])
    index = resolve_feature(feature, names)
    values = column_values(X, index).astype(float)
    if np.ptp(values) == 0.0:
        raise ValueError(f"feature {names[index]!r} is constant; partial dependence is undefined.")

    grid = np.unique(np.quantile(values, np.linspace(low, high, int(grid_resolution))))
    curves = [
        predictor.response(set_column(X, index, value), proba_class=proba_class)
        for value in grid
    ]
    stacked = np.vstack(curves)
    average = stacked.mean(axis=1)

    individual = None
    if kind == "both":
        rng = np.random.default_rng(random_state)
        sample = min(int(ice_samples or 50), n_rows(X))
        rows = take_rows(X, rng.choice(n_rows(X), size=sample, replace=False))
        individual = [
            [float(value) for value in predictor.response(set_column(rows, index, grid_value),
                                                         proba_class=proba_class)]
            for grid_value in grid
        ]
        individual = [list(column) for column in zip(*individual, strict=False)]

    return PartialDependence(
        feature=names[index],
        grid=[float(value) for value in grid],
        average=[float(value) for value in average],
        individual=individual,
        response=_response_label(predictor, proba_class),
        mode=predictor.mode,
    )


@dataclass
class LocalExplanation:
    """Row-level occlusion explanation for one prediction.

    Attributes:
        row_index: Positional index in the reference matrix (``None`` if synthetic).
        prediction: The simulated response of the unmodified row.
        contributions: ``[{feature, value, delta, std}]`` sorted by ``|delta|``,
            where ``delta`` is the mean response change when that feature is replaced
            by values drawn from the background sample.
        response: ``"prediction"`` or ``"probability[<class>]"``.
        mode: Execution mode of the predictions.
    """

    row_index: int | None
    prediction: float
    contributions: list[dict[str, Any]]
    response: str
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self, top_k: int | None = None) -> str:
        rows = self.contributions if top_k is None else self.contributions[:top_k]
        lines = [
            f"Row {self.row_index}: {self.response} = {self.prediction:.6g} "
            f"(mode `{self.mode}`)",
            "",
            "| feature | value | mean Δ | std |",
            "| :--- | ---: | ---: | ---: |",
        ]
        lines += [
            f"| `{row['feature']}` | {row['value']:.6g} | {row['delta']:.6g} | "
            f"{row['std']:.6g} |"
            for row in rows
        ]
        return "\n".join(lines)


def local_explanations(
    model: Any,
    X: Any,
    *,
    rows: Any = None,
    background: Any = None,
    n_background: int = 32,
    top_k: int | None = None,
    proba_class: int | None = 1,
    random_state: int = 0,
    task: str | None = None,
) -> list[LocalExplanation]:
    """Occlusion attributions for individual rows (client-side, simulated output).

    For every feature, the row's value is replaced by ``n_background`` values drawn
    from a background sample and the mean response change is recorded. This is an
    honest *local* attribution: it measures what the circuit does when one raw
    feature moves, including quantisation effects, and it does not assume additivity.

    Args:
        model: Fitted pipeline / predictor / bundle.
        X: Raw client-side features used as the background pool.
        rows: Positional indices (or a matrix of rows) to explain; default first row.
        background: Replacement pool; default ``X``.
        n_background: Replacements sampled per feature.
        top_k: Keep only the ``top_k`` largest absolute-Δ features per row.
        proba_class: Class column for classifiers; ``None`` for labels.
        random_state: Seed for the background draws.
        task: Optional task override.

    Returns:
        One :class:`LocalExplanation` per explained row.
    """
    predictor = as_predictor(model, task=task)
    names = feature_names(X, np.shape(X)[1])
    pool = X if background is None else background
    rng = np.random.default_rng(random_state)
    if rows is None:
        selected = take_rows(X, [0])
        positions: list[int | None] = [0]
    elif hasattr(rows, "iloc") or (hasattr(rows, "__array__") and np.ndim(rows) == 2):
        selected = rows
        positions = [None] * n_rows(selected)
    else:
        positions = [int(index) for index in (rows if np.ndim(rows) else [rows])]
        selected = take_rows(X, positions)

    base = predictor.response(selected, proba_class=proba_class)
    replacements = [
        take_rows(pool, rng.choice(n_rows(pool), size=min(int(n_background), n_rows(pool)),
                                   replace=False))
        for _ in range(int(n_background))
    ]

    results: list[LocalExplanation] = []
    for position, row_index in enumerate(positions):
        row = take_rows(selected, [position])
        contributions = []
        for index, name in enumerate(names):
            value = float(column_values(row, index)[0])
            deltas = np.empty(len(replacements), dtype=float)
            for repeat, replacement in enumerate(replacements):
                candidate = set_column(row, index, float(column_values(replacement, index)[0]))
                deltas[repeat] = float(predictor.response(candidate,
                                                          proba_class=proba_class)[0])
            deltas -= float(base[position])
            contributions.append(
                {
                    "feature": name,
                    "value": value,
                    "delta": float(deltas.mean()),
                    "std": float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0,
                }
            )
        contributions.sort(key=lambda item: abs(item["delta"]), reverse=True)
        if top_k is not None:
            contributions = contributions[: int(top_k)]
        results.append(
            LocalExplanation(
                row_index=row_index,
                prediction=float(base[position]),
                contributions=contributions,
                response=_response_label(predictor, proba_class),
                mode=predictor.mode,
            )
        )
    return results
