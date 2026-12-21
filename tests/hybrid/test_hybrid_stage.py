"""Hybrid compiler stage: calibration warnings and the float-vs-simulated gate."""

from __future__ import annotations

import numpy as np
import pytest

from hesurrogate.adapters.hybrid import HybridPipelineError, HybridSplitPipeline
from hesurrogate.compiler.hybrid_stage import HybridCompilerStage
from tests.hybrid.conftest import features, make_mlp


def test_calibration_warns_on_small_and_constant_inputsets(hybrid_pipeline):
    stage = HybridCompilerStage()
    small = stage.calibrate(hybrid_pipeline, features(3))
    assert small.ok is True
    assert any("calibration rows" in warning for warning in small.warnings)

    constant = features(12)
    constant[:, 2] = 1.0
    report = stage.calibrate(hybrid_pipeline, constant)
    assert any("constant" in warning for warning in report.warnings)


def test_strict_calibration_raises(hybrid_pipeline):
    with pytest.raises(HybridPipelineError, match="strict calibration failed"):
        HybridCompilerStage(strict=True).calibrate(hybrid_pipeline, features(3))


def test_calibration_refuses_non_finite_inputs(hybrid_pipeline):
    broken = features(5)
    broken[0, 1] = np.inf
    with pytest.raises(HybridPipelineError, match="NaN/inf"):
        HybridCompilerStage().calibrate(hybrid_pipeline, broken)


def test_stage_compiles_and_verifies_a_fresh_pipeline():
    pipeline = HybridSplitPipeline(make_mlp(), ["linear1"], model_name="mlp-stage")
    result = HybridCompilerStage().run(pipeline, features(4), features(5), n_bits=4)
    assert result.passed is True
    assert result.calibration.n_rows == 4
    assert result.verification.decisions_agree_fraction == 1.0
    assert result.verification.n_rows == 5
    assert result.summary["structure"] == "hybrid"
    assert result.to_dict()["passed"] is True


def test_verification_catches_divergence(hybrid_pipeline, monkeypatch):
    flipped = np.asarray(hybrid_pipeline.predict_float(features(3))) ^ 1
    monkeypatch.setattr(hybrid_pipeline, "predict_float", lambda X: flipped)
    report = HybridCompilerStage().verify(hybrid_pipeline, features(3), max_rows=3)
    assert report.passed is False
    assert report.decisions_agree_fraction == 0.0
    assert any("disagree" in failure for failure in report.failures)

    with pytest.raises(HybridPipelineError, match="hybrid verification failed"):
        HybridCompilerStage(strict=True).verify(hybrid_pipeline, features(3), max_rows=3)


def test_stage_rejects_a_split_pipeline():
    from sklearn.preprocessing import StandardScaler

    from hesurrogate.adapters.catalog import get_fhe_estimator
    from hesurrogate.core.split import SplitFHEPipeline

    split = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=50)),
        ]
    )
    with pytest.raises(HybridPipelineError, match="HybridSplitPipeline"):
        HybridCompilerStage().calibrate(split, features(3))
