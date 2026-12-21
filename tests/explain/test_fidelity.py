"""Clear-vs-FHE fidelity: the numbers that separate float from simulated."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hesurrogate.explain import circuit_statistics, fhe_fidelity_report


def test_classifier_fidelity_matches_an_independent_computation(tree_pipeline, toy):
    X, y, _ = toy
    report = fhe_fidelity_report(tree_pipeline, X, y)

    float_pred = tree_pipeline.predict_float(X)
    simulated = tree_pipeline.predict_simulate(X)
    assert report.reference == "float (unquantised, quantised input features)"
    assert report.mode == "simulate"
    assert report.predictions["agreement"] == pytest.approx(
        float(np.mean(float_pred == simulated))
    )
    assert report.predictions["n_disagreements"] == int(np.sum(float_pred != simulated))
    # Labels can survive while the probabilities move; that shift is the fidelity signal.
    assert report.classification["mean_abs_probability_delta"] > 0.0
    assert report.classification["ece_simulated"] >= 0.0
    assert report.classification["calibration_drift"] == pytest.approx(
        abs(report.classification["ece_simulated"] - report.classification["ece_reference"])
    )
    assert report.classification["label_distribution_tv"] >= 0.0
    json.dumps(report.to_dict())


def test_small_bit_widths_move_decisions(toy):
    """A 2-bit logistic regression must show label flips, not just probability drift."""
    from sklearn.preprocessing import StandardScaler

    from hesurrogate.adapters.catalog import get_fhe_estimator
    from hesurrogate.core.split import SplitFHEPipeline

    X, y, _ = toy
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=2, max_iter=300)),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    report = fhe_fidelity_report(pipeline, X, y)
    assert report.reference == "float (unquantised, raw features)"
    assert 0.0 < report.predictions["agreement"] < 1.0
    assert report.predictions["n_disagreements"] > 0


def test_regression_fidelity_reports_relative_deltas(ridge_pipeline, toy):
    X, _, y_reg = toy
    report = fhe_fidelity_report(ridge_pipeline, X, y_reg)

    assert "agreement" not in report.predictions
    assert report.predictions["relative_mae"] >= 0.0
    assert report.predictions["mae"] > 0.0
    assert report.regression["mae_simulated"] >= report.regression["mae_reference"]
    assert report.regression["r2_shift"] <= 0.0
    assert any("ECE" in item for item in report.not_applicable)
    json.dumps(report.to_dict())


def test_missing_targets_are_declared_not_dropped(tree_pipeline, toy):
    X, _, _ = toy
    report = fhe_fidelity_report(tree_pipeline, X)
    assert any("targets" in item for item in report.not_applicable)
    assert "ece_reference" not in report.classification


def test_circuit_statistics_name_their_source(tree_pipeline):
    statistics = circuit_statistics(tree_pipeline)
    assert "compiled concrete.fhe.Circuit" in statistics["source"]
    assert isinstance(statistics["programmable_bootstrap_count"], int)
    assert statistics["maximum_integer_bit_width"] > 0
    assert "programmable_bootstrap_count" in statistics["statistics"]
    assert not any("per_parameter" in key for key in statistics["statistics"])


def test_fidelity_requires_a_compiled_circuit_and_matching_targets(toy):
    from sklearn.preprocessing import StandardScaler

    from hesurrogate.adapters.catalog import get_fhe_estimator
    from hesurrogate.core.split import SplitFHEPipeline

    X, y, _ = toy
    uncompiled = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=100)),
        ]
    ).fit(X, y)
    with pytest.raises(RuntimeError, match="compile"):
        fhe_fidelity_report(uncompiled, X, y)

    compiled = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=100)),
        ]
    ).fit(X, y)
    compiled.compile(X)
    with pytest.raises(ValueError, match="row count"):
        fhe_fidelity_report(compiled, X, y[:-1])
