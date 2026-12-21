"""TFHE-rs ciphertext-format gate (plan §2 Phase 7.2).

Two claims are pinned here, and they are different claims:

* the **structural** contract — which terminal estimators concrete-ml 1.9.0 accepts for the
  radix format, and at which bit width — is answered before a compile so a request fails
  with a reason instead of concrete-ml's bare ``AssertionError``;
* the **execution** contract — that the pinned ``concrete-python`` 2.10.0 cannot run such a
  circuit — is a refusal, because a radix circuit can be neither simulated nor executed
  (the abort itself is pinned in ``tests/compiler/test_tfhers_upstream_block.py``).

The opt-in path is exercised too: with ``allow_unmeasured_tfhe_rs=True`` the circuit does
compile, and the bundle then refuses to package it.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.adapters.tfhers import (
    TFHERS_REQUIRED_N_BITS,
    TFHERSError,
    normalise_ciphertext_format,
    require_tfhe_rs_support,
    tfhe_rs_status,
)
from hesurrogate.bundle.he_bundle import HEBundleState, HEModelBundle
from hesurrogate.core.split import SplitFHEPipeline


def _data(n: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(3.0, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    return X, y


def _pipeline(estimator_name: str, **params):
    X, y = _data()
    return SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator(estimator_name, **params)),
        ]
    ).fit(X, y)


# ------------------------------------------------------------------ format coercion
@pytest.mark.parametrize("raw", [None, "concrete", "CONCRETE", " tfhe-rs ", "TFHE-RS"])
def test_normalise_accepts_the_wire_values(raw):
    assert normalise_ciphertext_format(raw) in ("concrete", "tfhe-rs")


def test_normalise_accepts_the_concrete_ml_enum():
    from concrete.ml.common.utils import CiphertextFormat

    assert normalise_ciphertext_format(CiphertextFormat.CONCRETE) == "concrete"
    assert normalise_ciphertext_format(CiphertextFormat.TFHE_RS) == "tfhe-rs"


def test_normalise_rejects_an_unknown_format():
    with pytest.raises(TFHERSError, match="unknown ciphertext_format"):
        normalise_ciphertext_format("ckks")


# ------------------------------------------------------------------ structural contract
def test_tree_at_eight_bits_passes_the_structural_check():
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=8, max_depth=2)
    status = tfhe_rs_status(pipeline.fhe_estimator)
    assert status["structurally_supported"] is True
    assert status["structural_problems"] == []
    # Measured: tree estimators expand n_bits=8 into {"op_inputs": 8, "op_leaves": 8}.
    assert status["n_bits"] == TFHERS_REQUIRED_N_BITS
    assert status["simulate_supported"] is False


def test_tree_at_six_bits_is_structurally_refused():
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=6, max_depth=2)
    status = tfhe_rs_status(pipeline.fhe_estimator)
    assert status["structurally_supported"] is False
    assert any("n_bits" in problem for problem in status["structural_problems"])


def test_non_tree_estimator_is_structurally_refused():
    status = tfhe_rs_status(_pipeline("LogisticRegression", n_bits=8).fhe_estimator)
    assert status["structurally_supported"] is False
    assert any("LogisticRegression" in problem for problem in status["structural_problems"])


def test_require_support_names_the_estimator_for_a_wrong_class():
    pipeline = _pipeline("LogisticRegression", n_bits=8)
    with pytest.raises(TFHERSError) as excinfo:
        require_tfhe_rs_support(pipeline.fhe_estimator)
    assert "LogisticRegression" in str(excinfo.value)
    assert "ciphertext_format='concrete'" in str(excinfo.value)


# ------------------------------------------------------------------ stack refusal
def test_stack_refusal_names_the_versions_and_the_mechanism():
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=8, max_depth=2)
    with pytest.raises(TFHERSError) as excinfo:
        require_tfhe_rs_support(pipeline.fhe_estimator)
    message = str(excinfo.value)
    assert "concrete-python" in message
    assert "the size limit has been reached" in message
    assert "allow_unmeasured_tfhe_rs=True" in message


def test_pipeline_compile_refuses_tfhe_rs_by_default():
    X, _ = _data()
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=8, max_depth=2)
    with pytest.raises(TFHERSError, match="refusing ciphertext_format='tfhe-rs'"):
        pipeline.compile(X, ciphertext_format="tfhe-rs")
    assert pipeline.is_compiled is False


def test_pipeline_compile_refuses_a_structural_violation_even_when_unmeasured_is_allowed():
    X, _ = _data()
    pipeline = _pipeline("LogisticRegression", n_bits=8)
    with pytest.raises(TFHERSError, match="LogisticRegression"):
        pipeline.compile(X, ciphertext_format="tfhe-rs", allow_unmeasured_tfhe_rs=True)


def test_stage_refuses_tfhe_rs_instead_of_reporting_a_failed_compile():
    """A refused format is a caller error, not a CompilationResult with passed=False."""
    from hesurrogate.compiler.stage import FHECompilerStage

    X, _ = _data()
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=8, max_depth=2)
    stage = FHECompilerStage(ciphertext_format="tfhe-rs")
    with pytest.raises(TFHERSError, match="refusing"):
        stage.compile(pipeline, X)
    assert pipeline.is_compiled is False


def test_default_compile_records_the_concrete_format():
    X, _ = _data()
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=4, max_depth=2)
    pipeline.compile(X)
    assert pipeline.fhe_summary()["ciphertext_format"] == "concrete"
    assert pipeline.compile_params_["ciphertext_format"] == "concrete"


# --------------------------------------------------- opt-in path (compiles, cannot serve)
@pytest.mark.fhe_compile
def test_opt_in_compiles_but_bundling_is_refused(tmp_path):
    X, _ = _data()
    pipeline = _pipeline("DecisionTreeClassifier", n_bits=8, max_depth=2)
    circuit = pipeline.compile(X, ciphertext_format="tfhe-rs", allow_unmeasured_tfhe_rs=True)
    assert circuit is not None
    assert pipeline.fhe_summary()["ciphertext_format"] == "tfhe-rs"
    assert pipeline.tfhers_status_["stack_blocked"] is True
    # Measured structural cost of the radix format: 4 radix blocks per 8-bit input.
    assert circuit.size_of_inputs > 2 * pipeline.n_features_transformed_ * 8

    target = tmp_path / "radix.hebundle"
    with pytest.raises(HEBundleState, match="ciphertext_format='tfhe-rs'"):
        HEModelBundle(pipeline=pipeline, task_name="radix").save(target)
    assert not target.exists()
