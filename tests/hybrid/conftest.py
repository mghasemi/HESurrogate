"""Shared fixtures for the hybrid (P6.2b.1) tests: one compiled MLP and its bundle."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from hesurrogate.adapters.hybrid import HybridSplitPipeline
from hesurrogate.bundle.hybrid_bundle import HybridHEBundle


class SmallMLP(nn.Module):
    """4 → 8 → 2 with one named segment (``linear1``) designated for FHE."""

    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.linear1 = nn.Linear(4, hidden)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden, 2)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))


def make_mlp(hidden: int = 8) -> SmallMLP:
    torch.manual_seed(0)
    return SmallMLP(hidden).eval()


def features(n: int = 8) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 4))


@pytest.fixture(scope="session")
def hybrid_pipeline() -> HybridSplitPipeline:
    """A compiled pipeline used by adapter/stage tests (never exported)."""
    pipeline = HybridSplitPipeline(make_mlp(), ["linear1"], model_name="mlp", task="classifier")
    pipeline.compile(features(2), n_bits=4)
    return pipeline


@pytest.fixture(scope="session")
def bundle_source() -> HybridSplitPipeline:
    """A separate compiled pipeline whose export clears its private info."""
    pipeline = HybridSplitPipeline(
        make_mlp(), ["linear1"], model_name="mlp", task="classifier"
    )
    pipeline.compile(features(2), n_bits=4)
    return pipeline


@pytest.fixture(scope="session")
def hybrid_bundle(bundle_source, tmp_path_factory):
    X = features(8)
    expected_float = np.asarray(bundle_source.predict_float(X))
    expected_simulated = np.asarray(bundle_source.predict_simulate(X))
    directory = tmp_path_factory.mktemp("hybrid") / "mlp.hybridbundle"
    HybridHEBundle(
        pipeline=bundle_source,
        task_name="hybrid-toy",
        metrics={"accuracy_float": 1.0},
        model_version="v1",
    ).save(directory)
    return {
        "path": directory,
        "X": X,
        "expected_float": expected_float,
        "expected_simulated": expected_simulated,
    }