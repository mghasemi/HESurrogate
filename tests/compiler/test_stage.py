"""Tests for the Phase 3 stage: calibration, compilation and the verification gate.

Tier 1 (default) covers calibration arithmetic, artifact capture and simulation-only
verification on circuits that compile in well under a second. The encrypted gate is a
Tier-2 test (``fhe_execute``): it keygens twice and executes real TFHE on three rows.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.compiler.stage import (
    CalibrationError,
    FHECompilerStage,
    VerificationError,
)
from hesurrogate.core.split import SplitFHEPipeline


def _data(n: int = 60, d: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(3.0, 1.0, size=(n, d))])
    y = np.array([0] * n + [1] * n)
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def _tree(**params) -> SplitFHEPipeline:
    settings = {"n_bits": 4, "max_depth": 3, "random_state": 0, **params}
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("DecisionTreeClassifier", **settings)),
        ]
    )


def _linear(**params) -> SplitFHEPipeline:
    settings = {"n_bits": 4, "max_iter": 200, **params}
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", **settings)),
        ]
    )


# --------------------------------------------------------------------- P3.1
def test_calibration_reports_the_transformed_inputset():
    Xtr, Xte, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)

    report = FHECompilerStage().calibrate(pipeline, Xtr)
    assert report.ok is True
    assert report.n_rows == Xtr.shape[0]
    assert report.n_features == Xtr.shape[1]
    assert len(report.fingerprint) == 64
    # Bounds are those of the *transformed* features, i.e. roughly standard normal.
    assert all(-4.0 < low < 4.0 for low in report.bounds["min"])
    assert report.reference is None
    json.dumps(report.to_dict())


def test_calibration_measures_coverage_against_a_reference():
    Xtr, _, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    X_all = np.vstack([Xtr])

    narrow = FHECompilerStage().calibrate(pipeline, Xtr[:5], reference=X_all)
    assert narrow.reference is not None
    assert narrow.reference["inside_range_fraction"] < 1.0
    assert narrow.warnings, "a five-row calibration set must warn"

    wide = FHECompilerStage().calibrate(pipeline, Xtr, reference=X_all)
    assert wide.reference["inside_range_fraction"] == pytest.approx(1.0)


def test_calibration_flags_constant_and_too_small_inputsets():
    Xtr, _, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    constant = Xtr.copy()
    constant[:, 2] = 1.0

    report = FHECompilerStage().calibrate(pipeline, constant)
    assert 2 in report.constant_features
    assert any("constant" in warning for warning in report.warnings)
    assert any("calibration rows" in warning for warning in FHECompilerStage(
        min_calibration_rows=10_000
    ).calibrate(pipeline, constant).warnings)


def test_strict_calibration_fails_instead_of_warning():
    Xtr, _, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    with pytest.raises(CalibrationError, match="strict mode"):
        FHECompilerStage(strict=True).calibrate(pipeline, Xtr[:3])


def test_calibration_refuses_an_unfitted_or_nonfinite_inputset():
    from sklearn.exceptions import NotFittedError

    Xtr, _, ytr, _ = _data()
    with pytest.raises(NotFittedError):
        FHECompilerStage().calibrate(_linear(), Xtr)  # not fitted

    pipeline = _linear().fit(Xtr, ytr)
    broken = Xtr.copy()
    broken[0, 0] = np.nan
    with pytest.raises(CalibrationError, match="NaN/inf"):
        FHECompilerStage().calibrate(pipeline, broken)


# --------------------------------------------------------------------- P3.2
def test_compilation_records_the_profile_and_the_fingerprint():
    Xtr, _, ytr, _ = _data()
    pipeline = _tree().fit(Xtr, ytr)

    result = FHECompilerStage().compile(pipeline, Xtr)
    assert result.is_compiled is True
    assert result.error is None
    assert result.seconds > 0.0
    assert result.profile["max_integer_bit_width"] > 0
    assert result.profile["programmable_bootstrap_count"] > 0
    assert result.calibration_fingerprint == FHECompilerStage().calibrate(
        pipeline, Xtr
    ).fingerprint


def test_compilation_captures_debug_artifacts(tmp_path):
    Xtr, _, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    target = tmp_path / "artifacts"

    result = FHECompilerStage().compile(pipeline, Xtr, artifacts_dir=target)
    assert result.is_compiled is True
    assert result.artifacts_dir == str(target)
    assert any(name.endswith("mlir.txt") for name in result.artifact_files)
    assert any("initial.graph.txt" in name for name in result.artifact_files)
    assert (target / "environment.txt").is_file()


def test_a_failed_compile_is_reported_not_raised(monkeypatch):
    Xtr, _, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)

    def boom(self, *args, **kwargs):
        raise RuntimeError("NoParametersFound")

    monkeypatch.setattr(SplitFHEPipeline, "compile", boom)
    result = FHECompilerStage().compile(pipeline, Xtr)
    assert result.is_compiled is False
    assert "NoParametersFound" in result.error
    assert result.profile["is_compiled"] is False


# --------------------------------------------------------------------- P3.3
def test_simulate_only_verification_compares_decisions():
    Xtr, Xte, ytr, _ = _data()
    pipeline = _tree().fit(Xtr, ytr)
    stage = FHECompilerStage()
    stage.compile(pipeline, Xtr)

    report = stage.verify(pipeline, Xte)
    assert report.encrypted is False
    assert report.n_rows == 5
    comparison = report.comparisons["clear_vs_simulate"]
    assert comparison["decision_agreement"] >= 0.0
    assert report.passed is bool(comparison["passed"])
    json.dumps(report.to_dict())


def test_verification_refuses_a_circuit_that_was_never_compiled():
    Xtr, Xte, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    with pytest.raises(VerificationError, match="compiled circuit"):
        FHECompilerStage().verify(pipeline, Xte)


def test_encrypted_verification_requires_two_keygens():
    Xtr, Xte, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    stage = FHECompilerStage()
    stage.compile(pipeline, Xtr)
    with pytest.raises(VerificationError, match="two keygens"):
        stage.verify(pipeline, Xte, compare_encrypted=True, repeats=1)


def test_strict_stage_raises_on_a_failed_gate(monkeypatch):
    """A gate that fails must be able to stop the pipeline, not just log."""
    Xtr, Xte, ytr, _ = _data()
    pipeline = _tree().fit(Xtr, ytr)
    stage = FHECompilerStage(strict=True)
    stage.compile(pipeline, Xtr)

    original = pipeline.predict_simulate
    monkeypatch.setattr(
        SplitFHEPipeline,
        "predict_simulate",
        lambda self, X: np.full(len(X), 99),
    )
    with pytest.raises(VerificationError, match="verification failed"):
        stage.verify(pipeline, Xte)
    monkeypatch.setattr(SplitFHEPipeline, "predict_simulate", original)


def test_run_reports_the_whole_stage():
    Xtr, Xte, ytr, _ = _data()
    pipeline = _tree().fit(Xtr, ytr)
    result = FHECompilerStage().run(pipeline, Xtr, Xte, reference=np.vstack([Xtr, Xte]))

    assert result.calibration.ok is True
    assert result.compilation.is_compiled is True
    assert result.verification is not None
    assert result.passed is result.verification.passed
    payload = result.to_dict()
    json.dumps(payload)
    assert set(payload) == {"passed", "calibration", "compilation", "verification"}


def test_run_can_stop_after_compilation():
    Xtr, Xte, ytr, _ = _data()
    pipeline = _linear().fit(Xtr, ytr)
    result = FHECompilerStage().run(pipeline, Xtr, Xte, require_verification=False)
    assert result.verification is None
    assert result.compilation.is_compiled is True


# ------------------------------------------------------------------ Tier 2 gate
@pytest.mark.fhe_execute
def test_encrypted_execution_reproduces_simulation_over_two_keygens():
    """The release gate: decisions and values, on N=3 rows, with two keygens."""
    Xtr, Xte, ytr, _ = _data()
    pipeline = _tree().fit(Xtr, ytr)
    stage = FHECompilerStage()
    result = stage.run(
        pipeline,
        Xtr,
        Xte,
        compare_encrypted=True,
        repeats=2,
        max_rows=3,
        tolerance=0.0,
        decision_tolerance=0.0,
    )

    assert result.compilation.is_compiled is True
    verification = result.verification
    assert verification is not None
    assert verification.encrypted is True
    assert verification.n_rows == 3
    assert len(verification.comparisons["simulate_vs_execute"]) == 2
    for repeat in verification.comparisons["simulate_vs_execute"]:
        assert repeat["decisions_equal"] is True, repeat
        assert repeat["max_abs_diff"] == 0.0, repeat
        assert repeat["execute_seconds"] > 0.0
    assert verification.passed is True, verification.failures
