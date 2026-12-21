"""Accumulated local effects (ALE) for the simulated circuit boundary.

ALE is the right summary for a quantised model because it is *local*: it differences
predictions inside each bin of the conditioning feature, so a feature whose effect
is real only on part of its range is not averaged away (as partial dependence would
do). The cost is that ALE needs a grid of neighbouring points that the data actually
populates; empty bins are dropped rather than imputed.

Boundary: predictions come from the predictor's mode (``fhe="simulate"`` by default),
on raw client-side features. Binning happens on the client-side feature scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hesurrogate.explain._data import (
    column_values,
    feature_names,
    jsonable,
    resolve_feature,
    set_column,
    take_rows,
)
from hesurrogate.explain.predictor import as_predictor

__all__ = ["ALECurve", "accumulated_local_effects", "ale_curve"]


@dataclass
class ALECurve:
    """First-order accumulated local effects of one feature.

    Attributes:
        feature: Feature name.
        grid: Bin edges, starting at the lower edge of the first non-empty bin.
        ale: Centred accumulated effect at each grid point (starts at 0).
        raw: Uncentred accumulation, useful to check the centring shift.
        counts: Rows per bin (``len(grid) - 1`` entries).
        response: ``"prediction"`` or ``"probability[<class column>]"``.
        mode: Execution mode of the predictions.
        bins: Number of edges requested before empty bins were dropped.
    """

    feature: str
    grid: list[float]
    ale: list[float]
    raw: list[float]
    counts: list[int]
    response: str
    mode: str
    bins: int

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self, max_rows: int = 12) -> str:
        step = max(1, len(self.grid) // max_rows)
        picked = list(range(0, len(self.grid), step))
        lines = [
            f"`{self.feature}` — ALE of {self.response}, mode `{self.mode}`, "
            f"{len(self.counts)} populated bins",
            "",
            "| value | ALE (centred) | rows |",
            "| ---: | ---: | ---: |",
        ]
        for position in picked:
            rows = self.counts[position - 1] if position else 0
            lines.append(f"| {self.grid[position]:.6g} | {self.ale[position]:.6g} | {rows} |")
        return "\n".join(lines)


def _bin_edges(values: np.ndarray, bins: int) -> np.ndarray:
    """Quantile edges, or the observed values when the feature is (nearly) discrete."""
    unique = np.unique(values)
    if unique.size <= bins:
        return unique.astype(float)
    return np.unique(np.quantile(values, np.linspace(0.0, 1.0, bins + 1)))


def ale_curve(
    model: Any,
    X: Any,
    feature: str | int,
    *,
    bins: int = 20,
    proba_class: int | None = 1,
    task: str | None = None,
) -> ALECurve:
    """Accumulated local effects of one feature on the simulated response.

    Args:
        model: Fitted pipeline / predictor / bundle.
        X: Raw client-side reference features.
        feature: Name or positional index.
        bins: Quantile bins (collapsed to unique values for discrete features).
        proba_class: Class column for classifiers; ``None`` for labels.
        task: Optional task override.

    Returns:
        An :class:`ALECurve` starting at zero and centred by its row-weighted mean.

    Raises:
        ValueError: If ``bins < 2`` or the feature is constant.
    """
    if int(bins) < 2:
        raise ValueError("bins must be at least 2")
    predictor = as_predictor(model, task=task)
    names = feature_names(X, np.shape(X)[1])
    index = resolve_feature(feature, names)
    values = column_values(X, index).astype(float)
    if np.ptp(values) == 0.0:
        raise ValueError(f"feature {names[index]!r} is constant; ALE is undefined.")

    edges = _bin_edges(values, int(bins))
    if edges.size < 2:
        raise ValueError(f"feature {names[index]!r} has fewer than two distinct values.")

    grid = [float(edges[0])]
    raw = [0.0]
    counts: list[int] = []
    cumulative = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=False):
        inside = (values >= lower) & (values <= upper if upper == edges[-1] else values < upper)
        rows = int(inside.sum())
        if rows == 0:  # an empty quantile bin carries no local effect
            continue
        subset = take_rows(X, np.flatnonzero(inside))
        low_response = predictor.response(set_column(subset, index, float(lower)),
                                          proba_class=proba_class)
        high_response = predictor.response(set_column(subset, index, float(upper)),
                                           proba_class=proba_class)
        cumulative += float(np.mean(high_response - low_response))
        grid.append(float(upper))
        raw.append(cumulative)
        counts.append(rows)

    weights = np.asarray(counts, dtype=float) / float(sum(counts))
    centred = np.asarray(raw[1:], dtype=float) - float(np.sum(weights * np.asarray(raw[1:])))
    ale = [0.0] + [float(value) for value in centred]

    response = "prediction"
    if predictor.task == "classifier" and proba_class is not None:
        response = f"probability[class column {proba_class}]"
    return ALECurve(
        feature=names[index],
        grid=grid,
        ale=ale,
        raw=raw,
        counts=counts,
        response=response,
        mode=predictor.mode,
        bins=int(bins),
    )


def accumulated_local_effects(
    model: Any,
    X: Any,
    features: Any = None,
    *,
    bins: int = 20,
    top_n: int | None = None,
    proba_class: int | None = 1,
    task: str | None = None,
) -> list[ALECurve]:
    """ALE curves for several features, optionally capped at ``top_n``.

    Args:
        model: Fitted pipeline / predictor / bundle.
        X: Raw client-side reference features.
        features: Names/indices; default all features, capped at ``top_n`` (or 6).
        bins: Quantile bins per feature.
        top_n: Maximum number of features to profile.
        proba_class: Class column for classifiers; ``None`` for labels.
        task: Optional task override.

    Returns:
        One :class:`ALECurve` per selected feature.
    """
    names = feature_names(X, np.shape(X)[1])
    if features is None:
        limit = int(top_n or 6)
        selected = list(range(min(limit, len(names))))
    elif isinstance(features, (str, int, np.integer)):
        selected = [resolve_feature(features, names)]
    else:
        selected = [resolve_feature(feature, names) for feature in features]
    return [
        ale_curve(model, X, index, bins=bins, proba_class=proba_class, task=task)
        for index in selected
    ]
