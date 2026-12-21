"""Nested CV through fit → compile → simulate, and its failure accounting."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.explain import nested_cv_score


def _factory(**params):
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "LogisticRegression", n_bits=int(params.get("n_bits", 4)), max_iter=100
                ),
            ),
        ]
    )


def test_nested_cv_selects_inside_every_outer_fold(toy):
    X, y, _ = toy
    result = nested_cv_score(
        _factory,
        X,
        y,
        {"n_bits": [3, 4]},
        outer_splits=2,
        inner_splits=2,
        calibration_fraction=0.4,
        min_calibration_rows=12,
        random_state=0,
    )

    assert result.mode == "simulate"
    assert result.scoring == "accuracy"
    assert result.outer_splits == 2 and result.inner_splits == 2
    assert len(result.folds) == 2
    # 2 candidates × 2 inner folds × 2 outer folds, plus one refit per outer fold.
    assert result.n_compilations == 2 * 2 * 2 + 2
    assert np.isfinite(result.mean_score)
    assert all(fold["n_test"] > 0 for fold in result.folds)
    assert result.elapsed_seconds > 0.0
    assert result.to_dict()["folds"]


def test_failed_candidates_are_recorded_not_raised(toy):
    X, y, _ = toy

    def factory(**params):
        if int(params.get("n_bits", 4)) > 4:
            raise ValueError("n_bits=5 is not supported by this estimator")
        return _factory(**params)

    result = nested_cv_score(
        factory,
        X,
        y,
        {"n_bits": [4, 5]},
        outer_splits=2,
        inner_splits=2,
        calibration_fraction=0.4,
        min_calibration_rows=12,
        random_state=0,
    )
    failures = [failure for fold in result.folds for failure in fold["failures"]]
    assert failures and "n_bits=5" in failures[0]["candidate"]
    assert all(fold["best_params"] == {"n_bits": 4} for fold in result.folds)
    assert np.isfinite(result.mean_score)


def test_strict_mode_raises_and_arguments_are_validated(toy):
    X, y, _ = toy
    with pytest.raises(ValueError, match="at least 2"):
        nested_cv_score(_factory, X, y, outer_splits=1)
    with pytest.raises(ValueError, match="calibration_fraction"):
        nested_cv_score(_factory, X, y, calibration_fraction=0.0)

    def broken(**params):
        raise RuntimeError("factory exploded")

    result = nested_cv_score(broken, X, y, outer_splits=2, inner_splits=2, strict=False)
    assert np.isnan(result.mean_score)
    with pytest.raises(RuntimeError, match="factory exploded"):
        nested_cv_score(broken, X, y, outer_splits=2, inner_splits=2, strict=True)
