"""SALib sensitivity, and the pinned δ incompatibility it replaces."""

from __future__ import annotations

import builtins

import numpy as np
import pytest

from hesurrogate.explain import sensitivity_indices


def test_sobol_indices_shape_and_accounting(linear_pipeline, toy):
    X, _, _ = toy
    result = sensitivity_indices(
        linear_pipeline, X, method="sobol", n_samples=16, features=[0, 1], random_state=0
    )
    assert result.method == "sobol"
    assert result.names == ["x0", "x1"]
    assert result.mode == "simulate"
    assert result.response.startswith("probability")
    assert set(result.indices) == {"S1", "ST", "S1_conf", "ST_conf"}
    assert all(len(values) == 2 for values in result.indices.values())
    # Sobol with first-order sampling: N * (D + 2) model evaluations.
    assert result.n_evaluations == 16 * (2 + 2)
    assert all(np.isfinite(values).all() for values in result.indices.values())


def test_sobol_is_deterministic(linear_pipeline, toy):
    X, _, _ = toy
    first = sensitivity_indices(
        linear_pipeline, X, method="sobol", n_samples=12, features=[0, 1], random_state=7
    )
    second = sensitivity_indices(
        linear_pipeline, X, method="sobol", n_samples=12, features=[0, 1], random_state=7
    )
    assert first.indices["ST"] == second.indices["ST"]


def test_morris_reports_mean_absolute_effects(linear_pipeline, toy):
    X, _, _ = toy
    result = sensitivity_indices(
        linear_pipeline,
        X,
        method="morris",
        n_samples=10,
        num_levels=4,
        features=[0, 2],
        random_state=0,
    )
    assert set(result.indices) == {"mu_star", "sigma", "mu_star_conf"}
    assert all(value >= 0.0 for value in result.indices["mu_star"])
    assert "elementary effect" in result.notes[-1]


def test_delta_estimator_is_bounded_and_documented(linear_pipeline, toy):
    X, _, _ = toy
    result = sensitivity_indices(
        linear_pipeline, X, method="delta", n_samples=32, num_resamples=3,
        features=[0, 1], random_state=0,
    )
    assert set(result.indices) == {"delta", "delta_conf"}
    assert all(0.0 <= value <= 1.0 for value in result.indices["delta"])
    assert any("np.trapezoid" in note for note in result.notes)


def test_unknown_method_and_too_few_features_are_rejected(linear_pipeline, toy):
    X, _, _ = toy
    with pytest.raises(ValueError, match="method"):
        sensitivity_indices(linear_pipeline, X, method="fourier")
    with pytest.raises(ValueError, match="at least two features"):
        sensitivity_indices(linear_pipeline, X, features=[0])


def test_missing_salib_names_the_extra(monkeypatch, linear_pipeline, toy):
    X, _, _ = toy
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "SALib" or name.startswith("SALib."):
            raise ModuleNotFoundError("No module named 'SALib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"hesurrogate\[extras\]"):
        sensitivity_indices(linear_pipeline, X, n_samples=8, features=[0, 1])


@pytest.mark.skipif(hasattr(np, "trapezoid"), reason="numpy>=2 restores SALib's δ path")
def test_salib_delta_is_broken_on_the_pinned_numpy():
    """Pins *why* the δ estimator is local: SALib 1.5.1 calls ``np.trapezoid``.

    If this ever stops raising (a numpy bump or a SALib release that uses ``np.trapz``),
    the local estimator should be revisited rather than kept by inertia.
    """
    from SALib.analyze import delta
    from SALib.sample import latin

    problem = {"num_vars": 2, "names": ["a", "b"], "bounds": [[0, 1], [0, 1]]}
    samples = latin.sample(problem, 32, seed=0)
    with pytest.raises(AttributeError, match="trapezoid"):
        delta.analyze(problem, samples, samples[:, 0] + samples[:, 1],
                      num_resamples=2, seed=0)
