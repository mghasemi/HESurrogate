"""HybridSplitPipeline: module selection, compilation and the simulate path."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hesurrogate.adapters.hybrid import HybridPipelineError, HybridSplitPipeline
from tests.hybrid.conftest import features, make_mlp


def test_module_names_are_validated_against_named_modules():
    with pytest.raises(HybridPipelineError, match="unknown module names"):
        HybridSplitPipeline(make_mlp(), ["does_not_exist"])
    with pytest.raises(HybridPipelineError, match="at least one module"):
        HybridSplitPipeline(make_mlp(), [])


def test_task_is_validated():
    with pytest.raises(HybridPipelineError, match="task must be"):
        HybridSplitPipeline(make_mlp(), ["linear1"], task="ranking")


def test_compile_then_simulate_matches_the_float_path(hybrid_pipeline):
    X = features(6)
    assert hybrid_pipeline.is_compiled
    float_pred = hybrid_pipeline.predict_float(X)
    simulated = hybrid_pipeline.predict_simulate(X)
    np.testing.assert_array_equal(float_pred, simulated)
    assert float_pred.shape == (6,)
    assert set(np.unique(float_pred)) <= {0, 1}

    proba = hybrid_pipeline.predict_proba(X)
    assert proba.shape == (6, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_summary_reports_structure_and_per_module_counters(hybrid_pipeline):
    summary = hybrid_pipeline.fhe_summary()
    assert summary["structure"] == "hybrid"
    assert summary["modules"][0]["module"] == "linear1"
    shape = next(iter(summary["modules"][0]["shapes"].values()))
    assert shape["n_bits"] == 4
    assert shape["max_integer_bit_width"] > 0
    assert summary["is_compiled"] is True
    assert "client-side" in summary["claim"]
    json.dumps(summary)

    profiles = hybrid_pipeline.circuit_profiles()
    assert set(profiles) == {"linear1"}


def test_execute_without_a_runtime_is_refused(hybrid_pipeline):
    with pytest.raises(HybridPipelineError, match="server_remote_address"):
        hybrid_pipeline.predict_fhe(features(2))


def test_bad_features_are_refused(hybrid_pipeline):
    with pytest.raises(HybridPipelineError, match="2-D"):
        hybrid_pipeline.predict_float(np.zeros(4))
    broken = features(2)
    broken[0, 0] = np.nan
    with pytest.raises(HybridPipelineError, match="NaN/inf"):
        hybrid_pipeline.predict_float(broken)
