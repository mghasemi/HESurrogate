# ruff: noqa: E402
"""Shared pytest configuration.

The test suite runs from a source checkout, so the repository root is put on
``sys.path`` explicitly. That keeps ``import hesurrogate`` working even when the
package has not been installed (``pip install -e .``) into the active
environment, which is the normal state of a throwaway CI container.
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --- shared Phase 6 fixtures (serving runtime, control plane, MCP) -------------------
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import HEModelBundle
from hesurrogate.bundle.registry import HEModelRegistry
from hesurrogate.core.split import SplitFHEPipeline


def toy_data(n: int = 30, seed: int = 0):
    """Two separated 4-feature blobs (60 rows) and their labels."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.5, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    order = np.random.default_rng(seed + 1).permutation(len(y))
    return X[order], y[order]


@pytest.fixture(scope="session")
def registry(tmp_path_factory):
    """A registry holding one compiled, registered bundle."""
    root = tmp_path_factory.mktemp("he-registry")
    X, y = toy_data()
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=300)),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    registry = HEModelRegistry(root)
    task_name = "toy-classifier"
    version = registry.register(
        HEModelBundle(pipeline=pipeline, task_name=task_name, metrics={"accuracy": 0.95})
    )
    return {
        "root": root,
        "task_name": task_name,
        "version": version,
        "X": X,
        "y": y,
        "pipeline": pipeline,
    }


@pytest.fixture(scope="session")
def bundle_dir(registry):
    from hesurrogate.bundle.registry import HEModelRegistry

    return HEModelRegistry(registry["root"]).bundle_path(
        registry["task_name"], registry["version"]
    )