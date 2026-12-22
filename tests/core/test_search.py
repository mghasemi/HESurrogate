"""Tests for `FHESurrogateSearch`, the AML bridge and `FHEAML` (plan §2 Phase 2.5).

What is being pinned: the search injects the FHE half of the space *only* where the
estimator declares it, the audit block reports what actually happened (including "the
per-fold ledger is empty because the search ran in worker processes"), and the AML path
cannot build a structure the FHE boundary would reject.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.evaluation import FHEPenalty, FHEScoringPipeline
from hesurrogate.core.objective import FHEObjective
from hesurrogate.core.search import (
    FHEAML,
    FHESurrogateSearch,
    default_metric_for,
    fhe_ml_config,
    to_split_pipeline,
)
from hesurrogate.core.split import FHEBoundaryError, SplitFHEPipeline


def _blobs(n: int = 20, d: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(3.0, 1.0, size=(n, d))])
    y = np.array([0] * n + [1] * n)
    return X, y


def _wrapper(n_bits: int = 4) -> FHEScoringPipeline:
    return FHEScoringPipeline(
        SplitFHEPipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "estimator",
                    get_fhe_estimator("LogisticRegression", n_bits=n_bits, max_iter=200),
                ),
            ]
        )
    )


# ------------------------------------------------------------------------ search
def test_search_injects_the_fhe_space_by_default():
    search = FHESurrogateSearch(estimator=_wrapper(), max_iter=2, min_evals=1)
    assert {"fhe_n_bits", "fhe_rounding_bits", "fhe_error_mode", "fhe_error_rate"} <= set(
        search.params
    )


def test_search_keeps_user_domains_on_top_of_the_defaults():
    from SKSurrogate.structsearch import Integer

    search = FHESurrogateSearch(
        estimator=_wrapper(), params={"fhe_n_bits": Integer(3, 3)}, max_iter=2, min_evals=1
    )
    assert search.params["fhe_n_bits"].lower == pytest.approx(2.51)  # Integer(3,3) pads
    assert "fhe_error_rate" in search.params  # defaults still present


def test_search_refuses_an_estimator_without_fhe_parameters():
    from SKSurrogate.structsearch import Integer

    with pytest.raises(ValueError, match="declares fhe_"):
        FHESurrogateSearch(
            estimator=StandardScaler(), params={"n_bits": Integer(2, 8)}, max_iter=2
        )


def test_search_refuses_a_scorer_that_cannot_read_the_circuit():
    from sklearn.metrics import make_scorer

    search = FHESurrogateSearch(
        estimator=_wrapper(), scoring=make_scorer(lambda y, p: 1.0), max_iter=2, min_evals=1
    )
    X, y = _blobs()
    with pytest.raises(TypeError, match="FHEObjective"):
        search.fit(X, y)


def test_search_builds_an_objective_including_the_merged_forbidden_rules():
    search = FHESurrogateSearch(
        estimator=_wrapper(), max_iter=2, min_evals=1, max_bit_width=24, metric="accuracy"
    )
    X, y = _blobs()
    search.fit(X, y)
    assert isinstance(search.objective_, FHEObjective)
    assert search.objective_.max_bit_width == 24
    names = {getattr(rule, "__name__", "") for rule in search.forbidden}
    assert any("p_error_conflicts" in name for name in names)
    assert any("comparisons_exceed" in name for name in names)


def test_default_metric_follows_the_estimator_task():
    from sklearn.linear_model import LinearRegression, LogisticRegression

    assert default_metric_for(LogisticRegression()) == "accuracy"
    assert default_metric_for(LinearRegression()) == "r2"


# ------------------------------------------------------------------------- audit
def test_audit_block_is_json_safe_and_reports_the_simulated_mode():
    X, y = _blobs()
    search = FHESurrogateSearch(
        estimator=_wrapper(), max_iter=2, min_evals=2, cv=2, random_state=0, max_bit_width=24
    ).fit(X, y)

    audit = search.to_audit_dict()
    json.dumps(audit)  # the whole bundle, not just our block

    block = audit["fhe"]
    assert block["evaluation_mode"] == "simulate"
    assert block["objective"]["metric"] == "accuracy"
    assert block["trials"]["n"] == len(search.evaluation_history_)
    assert block["per_fold_telemetry"]["complete"] is True  # n_jobs=1
    assert block["per_fold_telemetry"]["n_folds_scored"] > 0
    # Every trial row carries only its fhe_* knobs, coerced to JSON scalars.
    for row in block["per_trial"]:
        assert set(row["fhe_params"]) <= {
            "fhe_n_bits",
            "fhe_rounding_bits",
            "fhe_error_mode",
            "fhe_error_rate",
        }

    best = block["best"]
    assert best["profile"]["is_compiled"] is True
    assert best["profile"]["max_integer_bit_width"] > 0
    assert best["calibration"]["fingerprint"] and len(best["calibration"]["fingerprint"]) == 64
    assert best["telemetry"]["fhe_mode"] == "simulate"


def test_audit_block_marks_penalised_trials():
    X, y = _blobs()
    search = FHESurrogateSearch(
        estimator=_wrapper(), max_iter=2, min_evals=2, cv=2, random_state=0, max_bit_width=1
    ).fit(X, y)
    block = search.to_audit_dict()["fhe"]
    assert block["trials"]["penalised"] >= 1
    penalised = [row for row in block["per_trial"] if row["penalised"]]
    assert all(row["score"] == -FHEPenalty for row in penalised)


def test_clear_vs_simulate_delta_is_available_from_the_search():
    X, y = _blobs()
    search = FHESurrogateSearch(
        estimator=_wrapper(), max_iter=2, min_evals=2, cv=2, random_state=0, max_bit_width=24
    ).fit(X, y)
    delta = search.clear_vs_simulate_delta(X, y)
    assert delta is not None
    assert delta["accuracy_clear"] >= 0.9
    assert delta["accuracy_simulate"] >= 0.9


# ---------------------------------------------------------------- sklearn bridge
def test_to_split_pipeline_reuses_fitted_steps_without_refitting():
    X, y = _blobs()
    fitted = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)),
        ]
    ).fit(X, y)

    split = to_split_pipeline(fitted, X)
    assert isinstance(split, SplitFHEPipeline)
    assert split.check_fhe_compatibility() == []
    assert split.n_features_client_ == X.shape[1]
    assert split.n_features_transformed_ == X.shape[1]
    assert split.fhe_inputset_summary_["n_rows"] == X.shape[0]
    # The steps are the fitted ones: predictions are identical, and no compile happened.
    np.testing.assert_array_equal(split.predict(X), fitted.predict(X))
    assert split.is_compiled is False


def test_to_split_pipeline_rejects_a_structure_the_boundary_refuses():
    X, y = _blobs()
    fitted = Pipeline([("scaler", StandardScaler()), ("other", StandardScaler())]).fit(X, y)
    with pytest.raises(FHEBoundaryError, match="FHE"):
        to_split_pipeline(fitted, X)


# --------------------------------------------------------------------------- AML
def test_fhe_ml_config_only_names_catalogue_estimators():
    config = fhe_ml_config(
        ["LogisticRegression"], transformers={"sklearn.preprocessing.StandardScaler": {}}
    )
    assert "concrete.ml.sklearn.LogisticRegression" in config
    assert "sklearn.preprocessing.StandardScaler" in config

    full = fhe_ml_config()
    assert len([key for key in full if key.startswith("concrete.ml.sklearn.")]) > 5

    with pytest.raises(ValueError, match="not in the FHE estimator catalogue"):
        fhe_ml_config(["SupportVectorMachine"])


def test_fhe_aml_refuses_a_config_with_plaintext_predictors():
    with pytest.raises(ValueError, match="not FHE-compilable"):
        FHEAML(config={"sklearn.linear_model.LogisticRegression": {}}, length=1)


def test_fhe_aml_sequence_rules_keep_one_terminal_fhe_estimator():
    config = fhe_ml_config(
        ["LogisticRegression"], transformers={"sklearn.preprocessing.StandardScaler": {}}
    )
    aml = FHEAML(config=config, length=2)
    lr = "concrete.ml.sklearn.LogisticRegression"
    scaler = "sklearn.preprocessing.StandardScaler"

    assert aml._validate_sequence((scaler, lr)) is True
    # Two circuits: the boundary allows exactly one server-side terminal step.
    assert aml._validate_sequence((lr, lr)) is False


def test_fhe_aml_forwards_callbacks_and_converts_retained_models():
    """The end-to-end AML path: callbacks fire, structures convert, audit is honest."""
    X, y = _blobs(n=20, d=2)
    config = fhe_ml_config(
        ["LogisticRegression"], transformers={"sklearn.preprocessing.StandardScaler": {}}
    )
    events: list[dict] = []
    aml = FHEAML(
        config=config,
        length=2,
        min_random_evals=1,
        max_evals=2,
        cv=2,
        random_state=0,
        verbose=0,
        n_jobs=1,
        callbacks=[events.append],
    ).fit(X, y)

    assert events, "AML must forward callbacks to its inner SurrogateRandomCV"
    assert "params" in events[0] and "score" in events[0]

    pipelines = aml.split_pipelines(X)
    assert pipelines
    for split in pipelines.values():
        assert isinstance(split, SplitFHEPipeline)
        assert split.check_fhe_compatibility() == []

    block = aml.to_audit_dict()["fhe"]
    json.dumps(block)
    assert block["scores_are"] == "plaintext"
    assert block["fhe_estimators"] == ["LogisticRegression"]
    assert block["split_pipeline_models"] == len(pipelines)


def test_search_records_per_trial_fhe_telemetry_without_dropping_callbacks(tmp_path):
    X, y = _blobs()
    events: list[dict] = []
    search = FHESurrogateSearch(
        estimator=_wrapper(),
        max_iter=2,
        min_evals=1,
        cv=2,
        random_state=0,
        checkpoint_dir=str(tmp_path),
        callbacks=[events.append],
    )
    search.fit(X, y)

    assert events, "the caller callback must still fire"
    trials = search.fhe_trials_
    assert len(trials) == len(search.evaluation_history_)
    for trial in trials:
        assert trial["folds_scored"] == 2
        assert trial["status"] == "complete"
        assert 0.0 <= trial["cv_score"] <= 1.0
        assert trial["max_integer_bit_width"] >= 1
        assert "fhe_n_bits" in trial["params"]
    json.dumps(trials)
    block = search.to_audit_dict()["fhe"]
    assert len(block["candidate_trials"]) == len(trials)
    # The original callback list is restored after fit.
    assert search.callbacks == [events.append]
