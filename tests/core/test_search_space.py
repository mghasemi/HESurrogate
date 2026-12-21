"""Tests for the FHE search space (implementation plan §2 Phase 2.1).

Two things are being asserted: the translation from flat search knobs to Concrete's
`compile()` arguments is correct, and the domains are actually accepted by
SKSurrogate's own validator (otherwise the search would reject our space at fit time).
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from SKSurrogate.structsearch import Categorical, Integer, Real, SurrogateRandomCV

from hesurrogate.core.search_space import (
    FHEParameterSpace,
    compile_kwargs,
    fhe_domains,
    forbidden_rules,
    n_bits_for,
)


# ------------------------------------------------------------------------ domains
def test_domains_are_sk_surrogate_domain_objects():
    domains = fhe_domains()
    assert set(domains) == {"fhe_n_bits", "fhe_rounding_bits", "fhe_error_mode", "fhe_error_rate"}

    n_bits = domains["fhe_n_bits"]
    assert isinstance(n_bits, Integer)
    assert n_bits.VType == "integer"
    assert (n_bits.lower, n_bits.upper) == (1.51, 8.49)   # Integer(2, 8) pads by 0.49

    rounding = domains["fhe_rounding_bits"]
    assert isinstance(rounding, Categorical)
    # Default is (None,) only: concrete.ml.sklearn compile() has no such knob.
    assert rounding.items == [None]
    widened = fhe_domains(FHEParameterSpace(rounding_bits=(None, 4, 6)))["fhe_rounding_bits"]
    assert widened.items == [None, 4, 6]

    rate = domains["fhe_error_rate"]
    assert isinstance(rate, Real) and rate.scale == "log"
    assert (rate.lower, rate.upper) == (1e-4, 1e-1)

    assert domains["fhe_error_mode"].items == ["p_error", "global_p_error"]


def test_invalid_spaces_are_refused_at_construction_of_the_domains():
    with pytest.raises(ValueError, match="n_bits lower bound"):
        fhe_domains(FHEParameterSpace(n_bits=(1, 8)))
    with pytest.raises(ValueError, match="error_rate must satisfy"):
        fhe_domains(FHEParameterSpace(error_rate=(0.5, 0.1)))
    with pytest.raises(ValueError, match="unknown error modes"):
        fhe_domains(FHEParameterSpace(error_modes=("nonsense",)))


def test_domains_pass_sk_surrogate_search_space_validation():
    """The real contract: SKSurrogate's own validator must accept our domains."""

    class Dummy(BaseEstimator, ClassifierMixin):
        def __init__(self, fhe_n_bits=4, fhe_rounding_bits=None,
                     fhe_error_mode="p_error", fhe_error_rate=1e-3):
            self.fhe_n_bits = fhe_n_bits
            self.fhe_rounding_bits = fhe_rounding_bits
            self.fhe_error_mode = fhe_error_mode
            self.fhe_error_rate = fhe_error_rate

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.full(len(X), self.classes_[0])

    search = SurrogateRandomCV(estimator=Dummy(), params=fhe_domains(), max_iter=3, min_evals=1)
    search._validate_search_space()          # must not raise
    search._validate_pipeline_structure()    # dummy has no steps: also a no-op


# ---------------------------------------------------------------- compile kwargs
def test_compile_kwargs_maps_error_mode_to_one_knob():
    base = {"fhe_n_bits": 4, "fhe_rounding_bits": None, "fhe_error_rate": 1e-3}
    assert compile_kwargs({**base, "fhe_error_mode": "p_error"}) == {"p_error": 1e-3}
    assert compile_kwargs({**base, "fhe_error_mode": "global_p_error"}) == {"global_p_error": 1e-3}


def test_compile_kwargs_builds_rounding_threshold_bits():
    params = {"fhe_rounding_bits": 6, "fhe_error_mode": "p_error", "fhe_error_rate": 1e-3}
    kwargs = compile_kwargs(params)
    assert kwargs["rounding_threshold_bits"] == {"n_bits": 6, "method": "approximate"}
    assert "rounding_threshold_bits" not in compile_kwargs({**params, "fhe_rounding_bits": None})


def test_compile_kwargs_refuses_ambiguous_or_dangling_inputs():
    with pytest.raises(ValueError, match="exactly one"):
        compile_kwargs({"p_error": 1e-3, "global_p_error": 1e-3})
    with pytest.raises(ValueError, match="needs fhe_error_rate"):
        compile_kwargs({"fhe_error_mode": "p_error"})
    with pytest.raises(ValueError, match="without fhe_error_mode"):
        compile_kwargs({"fhe_error_rate": 1e-3})
    with pytest.raises(ValueError, match="unknown FHE search parameter"):
        compile_kwargs({"fhe_something_new": 1})
    with pytest.raises(ValueError, match="outside the space's range"):
        compile_kwargs({"fhe_error_mode": "p_error", "fhe_error_rate": 0.9})
    # Non-strict mode drops unknown knobs instead of raising, for exploratory calls.
    assert compile_kwargs({"fhe_something_new": 1}, strict=False) == {}


def test_compile_kwargs_accepts_explicit_error_knobs():
    assert compile_kwargs({"p_error": 5e-4}) == {"p_error": 5e-4}
    with pytest.raises(ValueError, match="supplied twice"):
        compile_kwargs({"p_error": 5e-4, "fhe_error_mode": "p_error", "fhe_error_rate": 1e-3})


def test_compile_kwargs_tolerates_a_boundary_sample_rounding_error():
    """A sampled endpoint can land an ULP outside the closed range and must still pass.

    Regression: SKSurrogate's ``Real(1e-4, 1e-1)`` produced ``0.10000000000000002`` in a
    real search, which the strict range check rejected — turning a legal candidate into a
    ``clear_fallback`` trial. The value is clipped into the interval instead.
    """
    sampled = 0.10000000000000002
    kwargs = compile_kwargs({"fhe_error_mode": "p_error", "fhe_error_rate": sampled})
    assert kwargs == {"p_error": 0.1}

    # A genuinely out-of-space rate still raises: the slack is an ULP allowance,
    # not a licence to compile arbitrary values.
    with pytest.raises(ValueError, match="outside the space's range"):
        compile_kwargs({"fhe_error_mode": "p_error", "fhe_error_rate": 0.5})


# --------------------------------------------------------------------- n_bits_for
def test_n_bits_for_rounds_and_bounds_checks():
    assert n_bits_for({"fhe_n_bits": 4.0}) == 4
    assert n_bits_for({}) is None
    with pytest.raises(ValueError, match="outside the space's range"):
        n_bits_for({"fhe_n_bits": 12})


# ---------------------------------------------------------------- forbidden rules
def test_forbidden_rule_rejects_both_error_knobs():
    rules = forbidden_rules()
    both = next(r for r in rules if "p_error_conflicts" in r.__name__)
    assert both({"p_error": 1e-3, "global_p_error": 1e-3}) is True
    assert both({"p_error": 1e-3}) is False
    # Once the flat knob is in play it is the single source of truth.
    assert both({"fhe_error_mode": "p_error", "p_error": 1e-3, "global_p_error": 1e-3}) is False


def test_comparison_budget_rule_watches_depth_times_estimators():
    rules = forbidden_rules(FHEParameterSpace(comparison_budget=64))
    rule = next(r for r in rules if "comparisons_exceed" in r.__name__)
    assert rule({"max_depth": 3, "n_estimators": 8}) is False     # 24 <= 64
    assert rule({"max_depth": 8, "n_estimators": 8}) is False     # 64 is the budget, not over it
    assert rule({"max_depth": 9, "n_estimators": 8}) is True      # 72 > 64
    assert rule({"max_depth": 4, "n_estimators": 4}) is False     # 16
    assert rule({"max_depth": 9}) is False                        # missing key: no opinion
    # Budget disabled: no such rule exists at all.
    assert not any("comparisons_exceed" in r.__name__ for r in
                   forbidden_rules(FHEParameterSpace(comparison_budget=None)))
