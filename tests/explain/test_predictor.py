"""The single funnel: modes, task resolution and the float-vs-quantised boundary."""

from __future__ import annotations

import numpy as np
import pytest

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.split import FHEPipelineNotCompiledError, SplitFHEPipeline
from hesurrogate.explain.predictor import CLAIMS, SimulationPredictor, as_predictor


def test_as_predictor_defaults_to_simulate(linear_pipeline):
    predictor = as_predictor(linear_pipeline)
    assert predictor.mode == "simulate"
    assert predictor.claim == CLAIMS["simulate"]
    assert as_predictor(predictor) is predictor


def test_uncompiled_pipeline_raises_the_actionable_error(toy):
    from sklearn.preprocessing import StandardScaler

    X, y, _ = toy
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=100)),
        ]
    ).fit(X, y)
    predictor = SimulationPredictor(pipeline)
    with pytest.raises(FHEPipelineNotCompiledError, match="compile"):
        predictor.predict(X)


def test_claims_cover_every_mode():
    assert set(CLAIMS) == {"float", "clear", "simulate", "execute"}
    assert "not encoded" in CLAIMS["simulate"] or "nothing was encrypted" in CLAIMS["simulate"]


def test_task_resolution_and_override(linear_pipeline, ridge_pipeline):
    assert as_predictor(linear_pipeline).task == "classifier"
    assert as_predictor(ridge_pipeline).task == "regressor"
    forced = as_predictor(linear_pipeline, task="regressor")
    assert forced.task == "regressor"


def test_response_is_probability_for_classifiers_and_value_for_regressors(
    linear_pipeline, ridge_pipeline, toy
):
    X, _, _ = toy
    predictor = as_predictor(linear_pipeline)
    probability = predictor.response(X)
    assert probability.shape == (len(X),)
    assert np.all((probability >= 0.0) & (probability <= 1.0))

    labels = predictor.response(X, proba_class=None)
    assert set(np.unique(labels)) <= {0.0, 1.0}

    values = as_predictor(ridge_pipeline).response(X)
    np.testing.assert_allclose(values, ridge_pipeline.predict_simulate(X).astype(float))


def test_proba_class_out_of_range_is_a_clear_error(linear_pipeline, toy):
    X, _, _ = toy
    with pytest.raises(ValueError, match="proba_class"):
        as_predictor(linear_pipeline).response(X, proba_class=5)


def test_float_and_clear_are_different_paths(linear_pipeline, tree_pipeline, toy):
    """`predict_clear` is the quantised graph with FHE off; `predict_float` is not.

    Pinned because the Phase 1 docstring called both "unquantised". The stored sklearn
    model's own input representation is measured, not assumed: linear estimators are
    fitted on raw features, trees on Concrete's quantised inputs.
    """
    X, _, _ = toy
    assert tree_pipeline.has_float_path()
    assert tree_pipeline.float_representation(X) == "quantised input features"
    assert linear_pipeline.float_representation(X) == "raw features"

    clear = tree_pipeline.predict_clear(X)
    simulated = tree_pipeline.predict_simulate(X)
    np.testing.assert_array_equal(clear, simulated)
    # A 4-bit logistic regression keeps labels but moves the probabilities.
    clear_proba = linear_pipeline.predict_proba_clear(X)
    float_proba = linear_pipeline.predict_proba_float(X)
    assert not np.allclose(clear_proba, float_proba, atol=1e-6)

    float_predictor = SimulationPredictor(linear_pipeline, mode="float")
    np.testing.assert_array_equal(
        float_predictor.predict(X), linear_pipeline.predict_float(X)
    )
    np.testing.assert_allclose(
        float_predictor.predict_proba(X), linear_pipeline.predict_proba_float(X)
    )


def test_estimator_without_a_float_path_says_so():
    class _QuantisedOnly:
        """Satisfies the terminal-estimator contract but exposes no float model."""

        is_compiled = True
        fhe_circuit = None

        def fit(self, X, y=None):
            return self

        def compile(self, X, **kwargs):
            return None

        def predict(self, X, fhe="disable"):
            return np.zeros(len(X))

    pipeline = SplitFHEPipeline([("estimator", _QuantisedOnly())]).fit(np.zeros((4, 2)))
    assert pipeline.has_float_path() is False
    with pytest.raises(AttributeError, match="no unquantised prediction path"):
        pipeline.predict_float(np.zeros((2, 2)))


def test_bad_mode_and_bad_object_are_rejected(linear_pipeline):
    with pytest.raises(ValueError, match="mode must be one of"):
        SimulationPredictor(linear_pipeline, mode="plaintext")
    with pytest.raises(TypeError, match="SplitFHEPipeline"):
        as_predictor(object())
