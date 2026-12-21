"""Split-conformal intervals (regression) and prediction sets (classification)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hesurrogate.explain import (
    split_conformal_prediction_sets,
    split_conformal_regression_interval,
)


def test_regression_interval_uses_the_finite_sample_level(ridge_pipeline, toy):
    X, _, y_reg = toy
    report = split_conformal_regression_interval(ridge_pipeline, X, y_reg, alpha=0.2)

    assert report.mode == "simulate"
    assert report.n_calibration == len(y_reg)
    assert report.q_level == pytest.approx(math.ceil((len(y_reg) + 1) * 0.8) / len(y_reg))
    assert np.isfinite(report.quantile)
    assert report.empirical_coverage >= 1.0 - 0.2 - 1e-12
    assert len(report.residuals) == len(y_reg)
    assert report.residuals == sorted(report.residuals)

    lower, upper = report.interval(ridge_pipeline, X[:5])
    centre = ridge_pipeline.predict_simulate(X[:5]).astype(float)
    np.testing.assert_allclose(lower, centre - report.quantile)
    np.testing.assert_allclose(upper, centre + report.quantile)
    json.dumps(report.to_dict())


def test_too_small_a_calibration_set_widens_to_infinity(ridge_pipeline, toy):
    X, _, y_reg = toy
    report = split_conformal_regression_interval(ridge_pipeline, X[:5], y_reg[:5], alpha=0.05)
    assert report.q_level > 1.0
    assert not np.isfinite(report.quantile)
    lower, upper = report.interval(ridge_pipeline, X[:2])
    assert np.all(np.isneginf(lower)) and np.all(np.isposinf(upper))


def test_prediction_sets_cover_and_stay_within_classes(linear_pipeline, toy):
    X, y, _ = toy
    report = split_conformal_prediction_sets(linear_pipeline, X, y, alpha=0.1)

    assert report.mode == "simulate"
    assert report.classes == [0, 1]
    assert report.empirical_coverage >= 0.9 - 1e-12
    assert report.mean_size >= 1.0
    sets = report.sets(linear_pipeline, X[:6])
    assert len(sets) == 6
    assert all(set(item) <= {0, 1} for item in sets)
    assert all(item for item in sets), "a conformal set is never empty at alpha < 1"
    json.dumps(report.to_dict())


def test_task_mismatch_and_alpha_are_rejected(linear_pipeline, ridge_pipeline, toy):
    X, y, y_reg = toy
    with pytest.raises(ValueError, match="regressor"):
        split_conformal_prediction_sets(ridge_pipeline, X, y_reg)
    with pytest.raises(ValueError, match="classifier"):
        split_conformal_regression_interval(linear_pipeline, X, y)
    with pytest.raises(ValueError, match="alpha"):
        split_conformal_regression_interval(ridge_pipeline, X, y_reg, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        split_conformal_prediction_sets(linear_pipeline, X, y, alpha=1.5)
