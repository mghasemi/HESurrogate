"""Permutation importance, partial dependence and row-level explanations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hesurrogate.explain import (
    local_explanations,
    partial_dependence,
    permutation_importance,
)


def _accuracy(pipeline, X, y) -> float:
    return float(np.mean(pipeline.predict_simulate(X) == y))


def test_permutation_importance_scores_the_simulated_boundary(linear_pipeline, toy):
    X, y, _ = toy
    result = permutation_importance(linear_pipeline, X, y, n_repeats=2, random_state=0)

    assert result.mode == "simulate"
    assert result.task == "classifier"
    assert result.scoring == "accuracy"
    assert result.baseline_score == pytest.approx(_accuracy(linear_pipeline, X, y))
    assert len(result.rows) == X.shape[1]
    assert {row["feature"] for row in result.rows} == {"x0", "x1", "x2", "x3"}
    means = [row["importance_mean"] for row in result.rows]
    assert means == sorted(means, reverse=True)


def test_permutation_importance_is_deterministic(linear_pipeline, toy):
    X, y, _ = toy
    first = permutation_importance(linear_pipeline, X, y, n_repeats=2, random_state=3)
    second = permutation_importance(linear_pipeline, X, y, n_repeats=2, random_state=3)
    assert [row["importance_mean"] for row in first.rows] == [
        row["importance_mean"] for row in second.rows
    ]


def test_permutation_importance_keeps_frame_names(linear_pipeline, toy):
    X, y, _ = toy
    frame = pd.DataFrame(X, columns=["age", "income", "debt", "score"])
    result = permutation_importance(linear_pipeline, frame, y, n_repeats=1, random_state=0)
    assert {row["feature"] for row in result.rows} == {"age", "income", "debt", "score"}
    selected = permutation_importance(
        linear_pipeline, frame, y, n_repeats=1, features=["income"], random_state=0
    )
    assert [row["feature"] for row in selected.rows] == ["income"]


def test_permutation_importance_validates_inputs(linear_pipeline, toy):
    X, y, _ = toy
    with pytest.raises(ValueError, match="n_repeats"):
        permutation_importance(linear_pipeline, X, y, n_repeats=0)
    with pytest.raises(ValueError, match="max_features"):
        permutation_importance(linear_pipeline, X, y, max_features=2)
    with pytest.raises(ValueError, match="Unknown feature"):
        permutation_importance(linear_pipeline, X, y, features=["nope"])
    with pytest.raises(ValueError, match="unique"):
        permutation_importance(linear_pipeline, X, y, features=["x0", "x0"])


def test_partial_dependence_stays_inside_the_observed_band(linear_pipeline, toy):
    X, _, _ = toy
    result = partial_dependence(linear_pipeline, X, 0, grid_resolution=6)

    assert result.feature == "x0"
    assert result.mode == "simulate"
    assert result.response.startswith("probability")
    assert len(result.grid) == len(result.average) == 6
    assert result.individual is None
    assert result.grid[0] >= np.quantile(X[:, 0], 0.05)
    assert result.grid[-1] <= np.quantile(X[:, 0], 0.95)
    assert all(np.isfinite(result.average))

    both = partial_dependence(linear_pipeline, X, 0, grid_resolution=4, kind="both",
                              ice_samples=3)
    assert len(both.individual) == 3
    assert all(len(curve) == 4 for curve in both.individual)


def test_partial_dependence_rejects_constant_features(linear_pipeline, toy):
    X, _, _ = toy
    flat = X.copy()
    flat[:, 2] = 0.5
    with pytest.raises(ValueError, match="constant"):
        partial_dependence(linear_pipeline, flat, 2)
    with pytest.raises(ValueError, match="grid_resolution"):
        partial_dependence(linear_pipeline, X, 0, grid_resolution=1)
    with pytest.raises(ValueError, match="kind"):
        partial_dependence(linear_pipeline, X, 0, kind="ice-only")


def test_local_explanations_rank_and_truncate(linear_pipeline, toy):
    X, _, _ = toy
    explanations = local_explanations(
        linear_pipeline, X, rows=[0, 4], n_background=5, top_k=2, random_state=0
    )
    assert [item.row_index for item in explanations] == [0, 4]
    for item in explanations:
        assert item.mode == "simulate"
        assert item.response.startswith("probability")
        assert len(item.contributions) == 2
        magnitudes = [abs(entry["delta"]) for entry in item.contributions]
        assert magnitudes == sorted(magnitudes, reverse=True)
        for entry in item.contributions:
            index = int(entry["feature"].lstrip("x"))
            assert entry["value"] == pytest.approx(X[item.row_index, index])
    json.dumps([item.to_dict() for item in explanations])

    stack = local_explanations(linear_pipeline, X, rows=X[:2], n_background=3, top_k=1)
    assert [item.row_index for item in stack] == [None, None]
