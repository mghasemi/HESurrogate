"""Accumulated local effects: bin accounting, centring, and honest refusals."""

from __future__ import annotations

import pytest

from hesurrogate.explain import accumulated_local_effects, ale_curve


def test_ale_accounts_for_every_row_and_starts_at_zero(linear_pipeline, toy):
    X, _, _ = toy
    curve = ale_curve(linear_pipeline, X, 0, bins=6)

    assert curve.feature == "x0"
    assert curve.mode == "simulate"
    assert curve.bins == 6
    assert len(curve.grid) == len(curve.ale) == len(curve.counts) + 1
    assert curve.ale[0] == 0.0
    assert sum(curve.counts) == len(X)
    assert curve.grid == sorted(curve.grid)
    # Centring makes the accumulation roughly zero-mean, not monotonically rising.
    assert min(curve.ale) < 0.0 < max(curve.ale)


def test_ale_is_deterministic(linear_pipeline, toy):
    X, _, _ = toy
    first = ale_curve(linear_pipeline, X, 1, bins=5)
    second = ale_curve(linear_pipeline, X, 1, bins=5)
    assert first.ale == second.ale
    assert first.counts == second.counts


def test_ale_refuses_degenerate_requests(linear_pipeline, toy):
    X, _, _ = toy
    with pytest.raises(ValueError, match="at least 2"):
        ale_curve(linear_pipeline, X, 0, bins=1)
    flat = X.copy()
    flat[:, 3] = 1.0
    with pytest.raises(ValueError, match="constant"):
        ale_curve(linear_pipeline, flat, 3)


def test_accumulated_local_effects_selects_features(linear_pipeline, toy):
    X, _, _ = toy
    curves = accumulated_local_effects(linear_pipeline, X, [0, 2], bins=4)
    assert [curve.feature for curve in curves] == ["x0", "x2"]

    default = accumulated_local_effects(linear_pipeline, X, bins=4)
    assert len(default) == min(6, X.shape[1])
