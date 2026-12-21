"""Shared fixtures for the Phase 5 explainability tests.

Circuits are compiled **once per session** (a logistic regression compiles in ~0.05 s,
a depth-3 tree in ~0.4 s) and are only read afterwards. Everything stays in Tier 1:
no keygen, no ``fhe="execute"``.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline


@pytest.fixture(scope="session")
def toy():
    """Two overlapping 4-feature blobs (60 rows) plus a smooth regression target."""
    rng = np.random.default_rng(0)
    n = 30
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.0, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    y_reg = 2.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(0.0, 0.15, len(y))
    order = np.random.default_rng(1).permutation(len(y))
    return X[order], y[order], y_reg[order]


def _fit_data():
    rng = np.random.default_rng(0)
    n = 30
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.0, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    y_reg = 2.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(0.0, 0.15, len(y))
    return X, y, y_reg


@pytest.fixture(scope="session")
def linear_pipeline(toy):
    X, y, _ = toy
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=300)),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    return pipeline


@pytest.fixture(scope="session")
def tree_pipeline(toy):
    X, y, _ = toy
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "DecisionTreeClassifier", n_bits=2, max_depth=3, random_state=0
                ),
            ),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    return pipeline


@pytest.fixture(scope="session")
def ridge_pipeline(toy):
    X, _, y_reg = toy
    pipeline = SplitFHEPipeline(
        [("scaler", StandardScaler()), ("estimator", get_fhe_estimator("Ridge", n_bits=4))]
    ).fit(X, y_reg)
    pipeline.compile(X)
    return pipeline
