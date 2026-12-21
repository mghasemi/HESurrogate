"""Tests for `FHEScoringPipeline` (plan §2 Phase 2.2–2.3).

The load-bearing assertions: calibration data is the fold's *training* split, the
predictions actually come from the simulated circuit, and a compile failure becomes
recorded telemetry instead of an exception that would lose the fold.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.preprocessing import StandardScaler
from SKSurrogate.structsearch import SurrogateRandomCV

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.evaluation import FHEScoringPipeline
from hesurrogate.core.search_space import fhe_domains, forbidden_rules
from hesurrogate.core.split import SplitFHEPipeline


def _blobs(n: int = 40, d: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(3.0, 1.0, size=(n, d))])
    y = np.array([0] * n + [1] * n)
    return X, y


def _split_pipeline(**estimator_params) -> SplitFHEPipeline:
    params = {"max_iter": 200, **estimator_params}
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", **params)),
        ]
    )


# --------------------------------------------------------------------------- fit
def test_fit_compiles_on_the_rows_it_was_given():
    """Calibration must be the fit call's X — in CV that is the training split."""
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline(), fhe_n_bits=4).fit(X, y)

    assert wrapper.fhe_mode_ == "simulate"
    assert wrapper.fhe_failed is False
    telemetry = wrapper.get_fhe_telemetry()
    assert telemetry["is_compiled"] is True
    assert telemetry["calibration_n_rows"] == X.shape[0]
    assert telemetry["n_train_rows"] == X.shape[0]
    assert len(telemetry["calibration_fingerprint"]) == 64
    assert telemetry["max_integer_bit_width"] > 0
    assert telemetry["p_error"] > 0
    assert telemetry["compile_seconds"] >= 0.0
    assert telemetry["failed"] is False


def test_bit_width_is_pushed_into_the_terminal_estimator():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline(), fhe_n_bits=3).fit(X, y)
    assert wrapper.pipeline_.fhe_estimator.n_bits == 3
    assert wrapper.fhe_telemetry_["bit_width_params"] == {"n_bits": 3}


def test_predictions_come_from_the_simulated_circuit():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline(), fhe_n_bits=4).fit(X, y)

    np.testing.assert_array_equal(wrapper.predict(X), wrapper.pipeline_.predict_simulate(X))
    # ...and not from the plaintext path, which is a different claim.
    clear = wrapper.pipeline_.predict_clear(X)
    assert wrapper.predict(X).shape == clear.shape
    np.testing.assert_allclose(wrapper.predict_proba(X).sum(axis=1), 1.0, rtol=1e-6)


def test_clear_mode_is_available_and_labelled():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline(), simulate=False).fit(X, y)
    assert wrapper.fhe_mode_ == "clear"
    assert wrapper.fhe_telemetry_["is_compiled"] is False
    np.testing.assert_array_equal(wrapper.predict(X), wrapper.pipeline_.predict_clear(X))


def test_compile_at_fit_false_skips_compilation_but_still_fits():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline(), compile_at_fit=False).fit(X, y)
    assert wrapper.fhe_mode_ == "clear"
    assert wrapper.pipeline_.is_compiled is False
    assert wrapper.predict(X).shape == y.shape


# ------------------------------------------------------------------ failure policy
def test_compile_failure_is_recorded_not_raised(monkeypatch):
    """A candidate that cannot compile must cost a trial, not the whole search."""
    X, y = _blobs()

    def boom(self, *args, **kwargs):
        raise RuntimeError("NoParametersFound")

    monkeypatch.setattr(SplitFHEPipeline, "compile", boom)
    wrapper = FHEScoringPipeline(_split_pipeline(), fhe_n_bits=4).fit(X, y)

    assert wrapper.fhe_failed is True
    assert wrapper.fhe_mode_ == "clear_fallback"
    assert "NoParametersFound" in wrapper.fhe_failure_
    assert wrapper.fhe_telemetry_["is_compiled"] is False
    assert "NoParametersFound" in wrapper.fhe_telemetry_["compile_error"]
    # Predictions still work (plaintext), so the fold yields a score the scorer can
    # reject on the strength of recorded telemetry rather than a nan.
    assert wrapper.predict(X).shape == y.shape


def test_inconsistent_fhe_knobs_are_recorded_not_raised():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(
        _split_pipeline(), fhe_error_mode="p_error", fhe_error_rate=None
    ).fit(X, y)
    assert wrapper.fhe_failed is True
    assert "invalid FHE parameters" in wrapper.fhe_failure_


# --------------------------------------------------------------- sklearn contract
def test_wrapper_exposes_the_inner_estimator_type():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline())
    assert is_classifier(wrapper) is True           # delegated, before fitting
    check_scoring(wrapper, scoring="accuracy")      # sklearn accepts the wrapper
    clone(wrapper)                                  # the search clones candidates

    reg = FHEScoringPipeline(
        SplitFHEPipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", get_fhe_estimator("LinearRegression", n_bits=4)),
            ]
        )
    )
    assert is_classifier(reg) is False

    wrapper.fit(X, y)
    assert set(wrapper.classes_) == {0, 1}
    assert 0.0 <= wrapper.score(X, y) <= 1.0


def test_unfitted_access_is_loud():
    wrapper = FHEScoringPipeline(_split_pipeline())
    with pytest.raises(RuntimeError, match="not fitted"):
        wrapper.predict(np.zeros((2, 4)))
    assert wrapper.clear_vs_simulate_delta(np.zeros((2, 4)), np.zeros(2)) is None


# ----------------------------------------------------------------- clear-vs-fhe
def test_clear_vs_simulate_delta_reports_agreement_and_accuracy():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_split_pipeline(), fhe_n_bits=4).fit(X, y)
    delta = wrapper.clear_vs_simulate_delta(X, y)
    assert delta is not None
    assert delta["n_rows"] == float(X.shape[0])
    assert 0.0 <= delta["prediction_agreement"] <= 1.0
    assert delta["accuracy_clear"] >= 0.95
    assert delta["accuracy_simulate"] >= 0.95
    assert -1.0 <= delta["accuracy_shift"] <= 1.0


# ---------------------------------------------------------------- end to end (P2.2)
def test_surrogate_random_cv_runs_against_the_fhe_wrapper():
    """The acceptance criterion: a real search over real circuits, not a mock."""
    X, y = _blobs(n=30)
    wrapper = FHEScoringPipeline(_split_pipeline(), fhe_n_bits=4)
    search = SurrogateRandomCV(
        estimator=wrapper,
        params=fhe_domains(),
        forbidden=forbidden_rules(),
        scoring="accuracy",
        max_iter=4,
        min_evals=2,
        cv=2,
        random_state=0,
    ).fit(X, y)

    assert search.best_estimator_ is not None
    assert search.best_score_ >= 0.5, search.best_score_
    # The refit candidate must have produced a real circuit.
    best = search.best_estimator_
    assert best.fhe_mode_ == "simulate"
    assert best.fhe_telemetry_["is_compiled"] is True
    assert best.fhe_telemetry_["calibration_n_rows"] == X.shape[0]
