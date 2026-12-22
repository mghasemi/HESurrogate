"""Tests for the FHE boundary and the estimator catalogue (implementation plan §2 Phase 1.1–1.2).

Tier 1 (fast CI) covers structure, errors, telemetry and simulation. The single
Tier-2 test at the bottom needs keygen + encrypted execution and carries the
``fhe_execute`` marker so it stays out of the fast tier.

Every assertion here is about *behaviour that was measured*, not about aspirations:
see ``tests/test_environment_smoke.py`` for the API facts (simulation requires a
compiled circuit; bit-width is a method).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import (
    EXCLUDED_ESTIMATORS,
    EXCLUDED_FAMILIES,
    UnsupportedEstimatorError,
    catalog_table,
    check_fhe_estimator,
    get_catalog,
    get_fhe_estimator,
    is_fhe_estimator,
    list_fhe_estimators,
)
from hesurrogate.core.split import (
    FHEBoundaryError,
    FHEPipelineNotCompiledError,
    SplitFHEPipeline,
)


# --------------------------------------------------------------------------- data
def _blobs(n: int = 40, d: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(3.0, 1.0, size=(n, d))])
    y = np.array([0] * n + [1] * n)
    return X, y


def _pipeline(**estimator_params) -> SplitFHEPipeline:
    params = {"n_bits": 4, "max_iter": 200, **estimator_params}
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", **params)),
        ]
    )


# ------------------------------------------------------------------------ catalog
def test_catalog_entry_count_is_pinned():
    """Pin the catalogue size so docs drift (e.g. claiming 21) fails fast."""
    assert len(get_catalog()) == 20
    assert len(list_fhe_estimators()) == 20


def test_catalog_entries_are_importable_and_correct_type():
    """Every catalogue row must actually resolve to a class in concrete.ml.sklearn."""
    import concrete.ml.sklearn as cml

    catalog = get_catalog()
    assert len(catalog) >= 20
    for name, info in catalog.items():
        cls = getattr(cml, name, None)
        assert cls is not None, f"{name} is catalogued but absent from concrete.ml.sklearn"
        assert isinstance(cls, type), f"{name} resolves to {cls!r}, not a class"
        assert info.class_path.endswith(f".{name}")
        # Catalogue defaults must always produce a constructible, compilable-shaped
        # object (QNNs reject `n_bits`, so defaults live on EstimatorInfo).
        assert is_fhe_estimator(info.make()), f"{name} fails the FHE contract"


def test_catalog_excludes_are_really_absent():
    """The family exclusion list must describe estimators that genuinely do not exist."""
    import concrete.ml.sklearn as cml

    present = {n for n in dir(cml) if n[0].isupper()}
    for forbidden in ("LightGBMClassifier", "LightGBMRegressor", "SVC", "SVR",
                      "GaussianProcessClassifier", "GaussianProcessRegressor",
                      "RGFClassifier"):
        assert forbidden not in present, (
            f"{forbidden} now exists in concrete.ml.sklearn — the exclusion in "
            "EXCLUDED_FAMILIES is stale and the catalogue should adopt it"
        )
    assert set(EXCLUDED_FAMILIES) >= {"lightgbm", "rgf", "gaussian_process"}


def test_knn_is_excluded_because_it_cannot_compile():
    """KNeighborsClassifier exists in concrete.ml.sklearn but produces no circuit.

    Measured on concrete-ml 1.9.0: RuntimeError: NoParametersFound at n_bits 4/6,
    "function cannot be compiled" at n_bits 8. A catalogue entry that cannot be
    deployed would only waste search budget, so it is excluded with the evidence.
    """
    import concrete.ml.sklearn as cml

    assert hasattr(cml, "KNeighborsClassifier"), (
        "the exclusion note claims KNN exists but cannot compile — if the class is gone, "
        "the note must be updated"
    )
    assert "KNeighborsClassifier" in EXCLUDED_ESTIMATORS
    assert "NoParametersFound" in EXCLUDED_ESTIMATORS["KNeighborsClassifier"]
    assert "KNeighborsClassifier" not in get_catalog()

    with pytest.raises(KeyError) as excinfo:
        get_fhe_estimator("KNeighborsClassifier")
    assert "excluded" in str(excinfo.value).lower()


def test_catalog_filters_and_unknown_names():
    assert "LogisticRegression" in list_fhe_estimators(task="classification")
    assert "LinearRegression" not in list_fhe_estimators(task="classification")
    assert all(
        get_catalog()[n].family == "tree" for n in list_fhe_estimators(family="tree")
    )
    with pytest.raises(KeyError, match="not in the FHE estimator catalogue"):
        get_fhe_estimator("NotAModel")
    assert catalog_table().startswith("| Estimator |")


def test_is_fhe_estimator_is_structural():
    from sklearn.linear_model import LogisticRegression as SklearnLR

    assert is_fhe_estimator(get_fhe_estimator("LogisticRegression"))
    assert not is_fhe_estimator(SklearnLR())
    with pytest.raises(UnsupportedEstimatorError) as excinfo:
        check_fhe_estimator(SklearnLR())
    message = str(excinfo.value)
    assert "cannot be the fhe_estimator" in message
    # The message names what is missing, so the reader knows what to implement.
    assert "compile" in message and "fhe_circuit" in message


def test_check_fhe_estimator_rejects_a_class_not_an_instance():
    from concrete.ml.sklearn import LogisticRegression

    with pytest.raises(UnsupportedEstimatorError, match="must be an instance"):
        check_fhe_estimator(LogisticRegression)


# ----------------------------------------------------------------------- boundary
def test_boundary_rejects_plain_sklearn_terminal_estimator():
    pipe = SplitFHEPipeline(
        [("scaler", StandardScaler()), ("estimator", SklearnLinearRegression())]
    )
    problems = pipe.check_fhe_compatibility()
    assert problems and "cannot be the fhe_estimator" in problems[0]

    X, y = _blobs()
    with pytest.raises(FHEBoundaryError, match="violates the client/server FHE boundary"):
        pipe.fit(X, y)


def test_boundary_rejects_a_predictor_before_the_terminal_step():
    from concrete.ml.sklearn import LogisticRegression

    pipe = SplitFHEPipeline(
        [
            ("inner_model", LogisticRegression(n_bits=4)),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4)),
        ]
    )
    problems = pipe.check_fhe_compatibility()
    assert any("only the terminal step may be a predictor" in p for p in problems)


def test_boundary_rejects_fhe_estimator_in_a_non_terminal_position():
    pipe = SplitFHEPipeline(
        [
            ("already_encrypted", get_fhe_estimator("LogisticRegression", n_bits=4)),
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LinearRegression", n_bits=4)),
        ]
    )
    problems = pipe.check_fhe_compatibility()
    assert any("not the terminal step" in p for p in problems)


def test_boundary_rejects_passthrough_steps():
    pipe = SplitFHEPipeline(
        [
            ("skip", "passthrough"),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4)),
        ]
    )
    assert any("cannot skip a preprocessing step" in p for p in pipe.check_fhe_compatibility())


# ---------------------------------------------------------------------------- fit
def test_fit_then_clear_prediction_matches_the_manual_pipeline():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)

    scaler = StandardScaler().fit(X)
    manual = get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)
    manual.fit(scaler.transform(X), y)

    np.testing.assert_allclose(
        pipe.predict_clear(X), manual.predict(scaler.transform(X), fhe="disable")
    )
    assert pipe.n_features_in_ == X.shape[1]
    assert pipe.n_features_transformed_ == X.shape[1]
    assert pipe.is_compiled is False


def test_fit_records_dataframe_schema_and_enforces_column_order():
    X, y = _blobs()
    columns = ["amount", "age", "tenure", "score"]
    frame = pd.DataFrame(X, columns=columns)

    pipe = _pipeline().fit(frame, y)
    assert list(pipe.feature_names_in_) == columns
    assert pipe.predict(frame).shape == y.shape

    shuffled = frame[list(reversed(columns))]
    with pytest.raises(ValueError, match="Column mismatch at the client side"):
        pipe.predict(shuffled)


def test_fit_transform_returns_the_circuit_input_space():
    X, y = _blobs()
    pipe = _pipeline()
    transformed = pipe.fit_transform(X, y)
    np.testing.assert_allclose(transformed, StandardScaler().fit_transform(X))


def test_sklearn_ergonomics_survive_the_split():
    """clone / nested set_params / is_classifier are required by the Phase 2 search."""
    pipe = _pipeline()
    assert is_classifier(pipe)
    assert pipe.named_steps["estimator"].n_bits == 4

    pipe.set_params(estimator__n_bits=3)
    assert pipe.fhe_estimator.n_bits == 3

    cloned = clone(pipe)
    assert cloned.get_params()["estimator__n_bits"] == 3
    assert isinstance(cloned, SplitFHEPipeline)
    assert not hasattr(cloned, "n_features_in_")

    X, y = _blobs()
    pipe.fit(X, y)
    assert 0.0 <= pipe.score(X, y) <= 1.0
    assert set(pipe.classes_) == {0, 1}


def test_regressor_pipeline_is_not_a_classifier():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 0.1, 50)
    pipe = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LinearRegression", n_bits=4)),
        ]
    ).fit(X, y)
    assert not is_classifier(pipe)
    with pytest.raises(AttributeError, match="is a regressor"):
        pipe.predict_proba(X)


# ------------------------------------------------------------------ compile/simulate
def test_simulate_before_compile_raises_with_the_fix():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    with pytest.raises(FHEPipelineNotCompiledError) as excinfo:
        pipe.predict_simulate(X)
    message = str(excinfo.value)
    assert "pipeline.compile(X_calibration)" in message
    assert "replays the compiled circuit" in message


def test_compile_then_simulate_matches_clear_on_a_separable_problem():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    circuit = pipe.compile(X)

    assert pipe.is_compiled is True
    assert circuit is pipe.fhe_estimator.fhe_circuit
    assert (pipe.predict_simulate(X) == y).mean() >= 0.95
    assert (pipe.predict(X, fhe="simulate") == pipe.predict_simulate(X)).all()
    assert (pipe.predict(X) == pipe.predict_clear(X)).all()          # default = plaintext
    np.testing.assert_allclose(pipe.predict_proba(X).sum(axis=1), 1.0, rtol=1e-6)


def test_fhe_summary_is_json_safe_and_complete():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    before = pipe.fhe_summary()
    assert before["is_compiled"] is False
    assert before["estimator"] == "LogisticRegression"
    assert before["preprocessor_steps"] == ["scaler"]

    pipe.compile(X, p_error=0.01)
    after = pipe.fhe_summary()
    json.dumps(after)  # must be serialisable for manifests / audit exports
    assert after["is_compiled"] is True
    assert after["max_integer_bit_width"] > 0
    assert after["p_error"] > 0
    assert after["calibration_n_rows"] == X.shape[0]
    assert len(after["calibration_fingerprint"]) == 64
    assert after["concrete_ml_version"] == "1.9.0"
    assert after["n_bits"] == 4


def test_calibration_fingerprint_tracks_the_inputset():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    pipe.compile(X)
    full = pipe.fhe_summary()["calibration_fingerprint"]
    pipe.compile(X[:40])                                     # same pipeline, different inputset
    half = pipe.fhe_summary()["calibration_fingerprint"]
    assert full != half
    assert pipe.fhe_summary()["calibration_n_rows"] == 40


def test_calibration_inputset_validation():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)

    bad = X.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN/inf after preprocessing"):
        pipe.compile(bad)

    with pytest.raises(ValueError, match="features"):
        pipe.compile(X[:, :2])      # the client chain rejects the wrong raw width

    # The transformed-width guard is defensive (a preprocessor whose output width
    # changes after fit); exercise it directly on the validator.
    with pytest.raises(ValueError, match="transformed features"):
        pipe._validate_calibration_inputset(np.zeros((5, 2)))

    with pytest.warns(RuntimeWarning, match="constant across the calibration inputset"):
        flat = X.copy()
        flat[:, 2] = 7.0                       # this feature carries no information
        SplitFHEPipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)),
            ]
        ).fit(flat, y).compile(flat)


def test_compile_warns_on_a_tiny_calibration_set():
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    with pytest.warns(RuntimeWarning, match="only 5 calibration rows"):
        pipe.compile(X[:5])


def test_rounding_threshold_bits_is_refused_with_an_explanation_for_sklearn_estimators():
    """concrete.ml.sklearn compile() has no rounding knob — say so, don't TypeError."""
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    assert pipe.supports_rounding_threshold_bits() is False

    with pytest.raises(ValueError, match="not supported by this terminal estimator"):
        pipe.compile(X, rounding_threshold_bits={"n_bits": 6, "method": "approximate"})
    # The message must point at where the knob *does* exist.
    with pytest.raises(ValueError, match="concrete.ml.torch.compile"):
        pipe.compile(X, rounding_threshold_bits={"n_bits": 6, "method": "approximate"})


@pytest.mark.fhe_execute
def test_encrypted_execution_matches_simulation_through_the_pipeline():
    """Tier 2: the boundary survives the real cryptographic path."""
    X, y = _blobs()
    pipe = _pipeline().fit(X, y)
    circuit = pipe.compile(X)

    rows = np.vstack([X[0], X[5], X[-1], X[-5]])          # two of each class
    sim = pipe.predict_simulate(rows)
    circuit.keygen()
    enc = pipe.predict_fhe(rows)

    assert len(set(sim.tolist())) == 2, "batch is single-class; the test proves nothing"
    np.testing.assert_array_equal(sim, enc)
    np.testing.assert_array_equal(pipe.predict(rows, fhe="execute"), enc)
    # And the encrypted path must reproduce simulation on the whole set, not just 4 rows.
    np.testing.assert_array_equal(pipe.predict_simulate(X), pipe.predict(X, fhe="execute"))
