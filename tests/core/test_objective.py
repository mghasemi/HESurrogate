"""Tests for the circuit profiler and the FHE objective (plan §2 Phase 2.3–2.4).

The load-bearing assertions: the profile reports Concrete's own lowering numbers (not
our estimates), an over-budget circuit scores the sentinel instead of its metric, and a
candidate whose circuit never compiled can never be scored as if it were the FHE model.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from SKSurrogate.structsearch import SurrogateRandomCV, check_scoring_direction

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.evaluation import FHEPenalty, FHEScoringPipeline
from hesurrogate.core.objective import METRIC_NAMES, FHEObjective, circuit_profile
from hesurrogate.core.search_space import fhe_domains, forbidden_rules
from hesurrogate.core.split import SplitFHEPipeline


def _blobs(n: int = 30, d: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(3.0, 1.0, size=(n, d))])
    y = np.array([0] * n + [1] * n)
    return X, y


def _linear(n_bits: int = 4) -> SplitFHEPipeline:
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=n_bits, max_iter=200)),
        ]
    )


def _tree(max_depth: int = 3) -> SplitFHEPipeline:
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "DecisionTreeClassifier", n_bits=4, max_depth=max_depth, random_state=0
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------- profiler
def test_profile_reports_concrete_lowering_numbers():
    X, y = _blobs()
    pipeline = _linear()
    pipeline.fit(X, y)
    pipeline.compile(X)

    profile = circuit_profile(pipeline)
    assert profile["is_compiled"] is True
    assert profile["estimator"] == "LogisticRegression"
    assert profile["max_integer_bit_width"] > 0
    assert profile["p_error"] is not None and profile["p_error"] > 0
    assert profile["n_nodes"] > 0
    assert profile["n_inputs"] == 1 and profile["n_outputs"] == 1
    # A logistic regression is affine in the traced graph: no PBS at all. This is the
    # measured fact the catalogue's fhe_notes describe, read from the compiled circuit
    # rather than asserted from memory.
    assert profile["programmable_bootstrap_count"] == 0
    assert profile["complexity"] is not None and profile["complexity"] > 0
    assert profile["size_of_inputs_bytes"] > 0
    assert set(profile["op_counts"]) <= {"Input", "Constant", "Generic"}


def test_profile_counts_bootstraps_in_a_tree_circuit():
    """A tree circuit does contain PBS nodes — the count is what the budget checks."""
    X, y = _blobs()
    pipeline = _tree()
    pipeline.fit(X, y)
    pipeline.compile(X)

    profile = circuit_profile(pipeline)
    assert profile["programmable_bootstrap_count"] > 0
    assert profile["key_switch_count"] == profile["programmable_bootstrap_count"]


def test_profile_of_an_uncompiled_target_says_so_instead_of_zeroing():
    X, y = _blobs()
    pipeline = _linear()
    pipeline.fit(X, y)

    profile = circuit_profile(pipeline)
    assert profile["is_compiled"] is False
    assert profile["max_integer_bit_width"] is None
    assert profile["programmable_bootstrap_count"] is None
    assert profile["op_counts"] == {}


def test_profile_is_json_safe():
    X, y = _blobs()
    pipeline = _linear()
    pipeline.fit(X, y)
    pipeline.compile(X)
    json.dumps(circuit_profile(pipeline))  # raises TypeError if anything leaked


def test_profile_accepts_the_scoring_wrapper_and_raw_circuit():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_linear(), fhe_n_bits=4).fit(X, y)
    assert circuit_profile(wrapper)["is_compiled"] is True
    assert circuit_profile(wrapper.pipeline_.fhe_circuit_)["is_compiled"] is True


def test_latency_proxy_is_labelled_as_a_proxy():
    X, y = _blobs()
    pipeline = _linear()
    pipeline.fit(X, y)
    pipeline.compile(X)
    profile = circuit_profile(pipeline, latency_ms_proxy=1.5)
    assert profile["latency_ms_proxy"] == 1.5
    assert "NOT encrypted latency" in profile["latency_proxy_basis"]


# --------------------------------------------------------------------- objective
def test_objective_scores_the_metric_when_the_budget_holds():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_tree(), fhe_n_bits=4).fit(X, y)
    objective = FHEObjective("accuracy", max_bit_width=8, max_bootstrap_count=64)

    score = objective(wrapper, X, y)
    assert score >= 0.5
    report = objective.trial_log[-1]
    assert report["outcome"] == "scored"
    assert report["violations"] == []
    assert report["fhe_mode"] == "simulate"
    assert report["latency_ms_proxy"] > 0.0
    # Theoretical key-material proxy from circuit.statistics, recorded per fold.
    assert report["serialized_key_material_bytes"] is not None
    assert report["serialized_key_material_bytes"] > 0
    assert objective.ledger_summary()["n_scored"] == 1


def test_objective_penalises_an_over_budget_bit_width():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_tree(), fhe_n_bits=4).fit(X, y)
    objective = FHEObjective("accuracy", max_bit_width=2)

    assert objective(wrapper, X, y) == FHEPenalty
    report = objective.trial_log[-1]
    assert report["outcome"] == "rejected"
    assert any(v.startswith("bit_width") for v in report["violations"])
    assert objective.ledger_summary()["overflow_rejections"] == 1


def test_objective_penalises_an_over_budget_bootstrap_count():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_tree(), fhe_n_bits=4).fit(X, y)
    objective = FHEObjective("accuracy", max_bootstrap_count=0)
    assert objective(wrapper, X, y) == FHEPenalty
    assert "programmable_bootstrap_count" in objective.trial_log[-1]["violations"][0]


def test_objective_penalises_a_failed_compile():
    """A silent plaintext fallback must never score like a clean FHE candidate."""
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_linear(), fhe_n_bits=4).fit(X, y)
    wrapper.fhe_failure_ = "RuntimeError: NoParametersFound"
    wrapper.fhe_mode_ = "clear_fallback"
    objective = FHEObjective("accuracy")

    assert objective(wrapper, X, y) == FHEPenalty
    violations = objective.trial_log[-1]["violations"]
    assert any(v.startswith("compile_failed") for v in violations)
    assert objective.ledger_summary()["compile_failures"] == 1


def test_objective_rejects_an_uncompiled_candidate_by_default():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_linear(), compile_at_fit=False).fit(X, y)
    assert FHEObjective("accuracy")(wrapper, X, y) == FHEPenalty
    # ...and the same candidate is admissible when the caller says so explicitly.
    lenient = FHEObjective("accuracy", require_compiled=False)
    assert lenient(wrapper, X, y) >= 0.0


def test_latency_budget_uses_the_measured_proxy():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_linear(), fhe_n_bits=4).fit(X, y)
    objective = FHEObjective("accuracy", max_latency_ms=1e-9)
    assert objective(wrapper, X, y) == FHEPenalty
    assert "simulated latency proxy" in objective.trial_log[-1]["violations"][0]


def test_objective_accepts_every_declared_metric_on_a_classifier():
    X, y = _blobs()
    wrapper = FHEScoringPipeline(_linear(), fhe_n_bits=4).fit(X, y)
    for name in ("accuracy", "balanced_accuracy", "f1", "precision", "recall", "roc_auc"):
        assert name in METRIC_NAMES
        score = FHEObjective(name)(wrapper, X, y)
        assert score > 0.5, (name, score)


def test_objective_handles_a_regression_metric():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = 2.0 * X[:, 0] - X[:, 1]
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LinearRegression", n_bits=6)),
        ]
    )
    wrapper = FHEScoringPipeline(pipeline, fhe_n_bits=6).fit(X, y)
    objective = FHEObjective("neg_root_mean_squared_error")
    score = objective(wrapper, X, y)
    # Higher is better and a loss is bounded above by zero.
    assert score <= 0.0
    assert FHEObjective("r2")(wrapper, X, y) > 0.5


def test_construction_rejects_unlabelled_direction_and_positive_penalty():
    with pytest.raises(ValueError, match="greater_is_better"):
        FHEObjective(lambda y, p: 0.0)
    with pytest.raises(ValueError, match="penalty must be negative"):
        FHEObjective("accuracy", penalty=1.0)
    with pytest.raises(ValueError, match="unknown metric"):
        FHEObjective("nope_metric")


# ----------------------------------------------------------- sklearn/SKSurrogate
def test_objective_satisfies_the_scorer_protocol():
    """SKSurrogate refuses undirected scorers; this object must pass that check."""
    objective = FHEObjective("accuracy")
    assert check_scoring_direction(objective) is objective
    assert objective._sign == 1
    assert callable(objective._score_func)


def test_objective_drives_a_real_search_and_records_fhe_telemetry():
    X, y = _blobs(n=25)
    wrapper = FHEScoringPipeline(_linear(), fhe_n_bits=4)
    # 8 sampled bits on a 4-feature linear model lower to a 19–20-bit accumulator, so the
    # budget is set above that: the search is meant to find admissible candidates, not to
    # be defeated by a budget the data cannot meet.
    objective = FHEObjective("accuracy", max_bit_width=24)
    search = SurrogateRandomCV(
        estimator=wrapper,
        params=fhe_domains(),
        forbidden=forbidden_rules(),
        scoring=objective,
        max_iter=3,
        min_evals=2,
        cv=2,
        n_jobs=1,
        random_state=0,
    ).fit(X, y)

    assert search.best_score_ >= 0.5
    # The in-process ledger is complete because n_jobs=1.
    assert objective.ledger_summary()["n_folds_scored"] >= 4
    assert objective.ledger_summary()["max_integer_bit_width"] is not None


def test_impossible_budget_penalises_every_trial():
    """An unreachable budget must be visible as the sentinel in trial history, not as nan."""
    X, y = _blobs(n=20)
    wrapper = FHEScoringPipeline(_linear(), fhe_n_bits=4)
    objective = FHEObjective("accuracy", max_bit_width=1)
    search = SurrogateRandomCV(
        estimator=wrapper,
        params=fhe_domains(),
        scoring=objective,
        max_iter=2,
        min_evals=2,
        cv=2,
        n_jobs=1,
        random_state=0,
    ).fit(X, y)

    completed = [item for item in search.evaluation_history_ if item["status"] == "complete"]
    assert completed, "the search must still produce trial records"
    # The search negates scores into a minimised loss, so the negative sentinel appears
    # as +|FHEPenalty| in the history — deliberate, and impossible to confuse with a metric.
    assert all(item["score"] == -FHEPenalty for item in completed)
    assert objective.ledger_summary()["n_rejected"] >= 1
