"""Tests for the PyTorch / Brevitas-QAT / ONNX adapters (plan §2 Phase 1.3).

What is pinned: the adapters satisfy the terminal-estimator contract the split pipeline
enforces, they are the estimators for which `rounding_threshold_bits` actually reaches the
circuit, plaintext and simulated predictions are separately obtainable, and the two API
facts measured on concrete-ml 1.9 (ONNX opset 14 only, no `import_qat`) are enforced with
messages a caller can act on.

All compiles here are small (0.1–0.7 s measured); the encrypted path is a single Tier-2
test because keygen for a PBS-bearing MLP costs ~16 s on this host.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import (
    EXCLUDED_ESTIMATORS,
    UnsupportedEstimatorError,
    check_fhe_estimator,
)
from hesurrogate.adapters.neural import (
    ADAPTERS,
    BrevitasQATClassifier,
    BrevitasQATRegressor,
    ONNXFHEAdapter,
    TorchPTQAdapter,
    get_neural_estimator,
    list_neural_estimators,
)
from hesurrogate.core.search_space import FHEParameterSpace, fhe_domains
from hesurrogate.core.split import SplitFHEPipeline

torch = pytest.importorskip("torch", reason="the neural adapters need PyTorch")


def _blobs(n: int = 40, d: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(2.2, 1.0, size=(n, d))])
    X = X.astype(np.float32)
    y = np.array([0] * n + [1] * n)
    return X, y


def _trained_mlp(X, y, hidden: int = 8, epochs: int = 120, out: int = 2):
    torch.manual_seed(0)
    module = torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, out),
    )
    optimizer = torch.optim.Adam(module.parameters(), lr=0.05)
    loss_fn = torch.nn.CrossEntropyLoss()
    features, labels = torch.tensor(X), torch.tensor(y)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(module(features), labels).backward()
        optimizer.step()
    module.eval()
    return module


def _pipeline(estimator) -> SplitFHEPipeline:
    return SplitFHEPipeline([("scaler", StandardScaler()), ("estimator", estimator)])


def _export_onnx(module, path, *, dynamic: bool = False, opset: int = 14):
    torch.onnx.export(
        module,
        torch.zeros((1, 4), dtype=torch.float32),
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        dynamic_axes={"input": {0: "batch"}} if dynamic else None,
    )
    import onnx

    return onnx.load(str(path))


# ------------------------------------------------------------------- contract
def test_adapters_satisfy_the_terminal_estimator_contract():
    X, y = _blobs()
    for name in list_neural_estimators():
        cls = ADAPTERS[name]
        estimator = cls(module=_trained_mlp(X, y) if name != "ONNXFHEAdapter" else _onnx(X, y))
        check_fhe_estimator(estimator)  # raises unless fit/compile/predict/is_compiled/fhe_circuit
    assert list_neural_estimators() == sorted(ADAPTERS)


def test_neural_registry_refuses_unknown_names():
    with pytest.raises(ValueError, match="not a neural adapter"):
        get_neural_estimator("LogisticRegression")
    assert isinstance(get_neural_estimator("BrevitasQATClassifier", n_bits=4),
                      BrevitasQATClassifier)


def _onnx(X, y):
    import pathlib
    import tempfile

    return _export_onnx(_trained_mlp(X, y), pathlib.Path(tempfile.mkdtemp()) / "m.onnx")


# ------------------------------------------------------------ split pipeline
def test_torch_ptq_adapter_runs_through_the_split_pipeline():
    X, y = _blobs()
    pipeline = _pipeline(TorchPTQAdapter(_trained_mlp(X, y), n_bits=6)).fit(X, y)

    assert pipeline.supports_rounding_threshold_bits() is True
    clear = pipeline.predict_clear(X)
    assert set(np.unique(clear)) <= {0, 1}

    circuit = pipeline.compile(X)
    assert circuit.graph.maximum_integer_bit_width() > 0
    simulated = pipeline.predict_simulate(X)
    assert simulated.shape == clear.shape
    # Separate claims: the plaintext path is the float module, the simulated one is the
    # quantised circuit. Both are available and both are labelled by the call.
    np.testing.assert_array_equal(
        simulated,
        pipeline.fhe_estimator.predict(pipeline.calibration_inputset(X), fhe="simulate"),
    )


def test_qat_classifier_trains_and_compiles_with_rounding():
    X, y = _blobs()
    estimator = BrevitasQATClassifier(n_bits=4, epochs=40, hidden=8, random_state=0)
    pipeline = _pipeline(estimator).fit(X, y)

    assert pipeline.fhe_estimator._estimator_type == "classifier"
    clear_accuracy = float(np.mean(pipeline.predict_clear(X) == y))
    assert clear_accuracy >= 0.8, clear_accuracy

    summary_kwargs = {"rounding_threshold_bits": {"n_bits": 4, "method": "approximate"}}
    pipeline.compile(X, **summary_kwargs)
    profile = pipeline.fhe_summary()
    assert profile["max_integer_bit_width"] > 0
    assert profile["n_bits"] == 4
    simulated_accuracy = float(np.mean(pipeline.predict_simulate(X) == y))
    assert simulated_accuracy >= 0.8, simulated_accuracy
    np.testing.assert_allclose(
        pipeline.predict_proba_with(X[:3], fhe="simulate").sum(axis=1), 1.0, rtol=1e-6
    )


def test_qat_regressor_matches_float_and_simulated_predictions():
    """The two paths must compute the same function on a well-scaled target."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3)).astype(np.float32)
    y = (2.0 * X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=60)).astype(np.float64)

    estimator = BrevitasQATRegressor(n_bits=4, epochs=80, hidden=16, random_state=0)
    estimator.fit(X, y)
    float_pred = estimator.predict(X)
    float_r2 = 1.0 - np.sum((float_pred - y) ** 2) / np.sum((y - y.mean()) ** 2)
    assert float_r2 >= 0.9, float_r2

    estimator.compile(X)
    simulated = estimator.predict(X, fhe="simulate")
    simulated_r2 = 1.0 - np.sum((simulated - y) ** 2) / np.sum((y - y.mean()) ** 2)
    assert simulated_r2 >= 0.9, simulated_r2
    np.testing.assert_allclose(simulated, float_pred, atol=1e-3)


def test_onnx_adapter_compiles_and_reproduces_its_plaintext_path():
    X, y = _blobs()
    proto = _onnx(X, y)
    pipeline = _pipeline(ONNXFHEAdapter(proto, n_bits=6)).fit(X, y)

    clear = pipeline.predict_clear(X)
    pipeline.compile(X)
    simulated = pipeline.predict_simulate(X)
    # A PTQ ONNX model and its quantised circuit should agree on almost every row.
    assert float(np.mean(simulated == clear)) >= 0.9
    assert pipeline.fhe_summary()["max_integer_bit_width"] > 0


def test_onnx_adapter_chunks_a_fixed_batch_dimension():
    """An export without dynamic_axes pins batch=1; predictions must still work."""
    X, y = _blobs()
    proto = _export_onnx(_trained_mlp(X, y), _tmp_path("fixed.onnx"))
    estimator = ONNXFHEAdapter(proto, n_bits=6).fit(X, y)
    assert estimator.predict(X).shape == y.shape


def test_onnx_adapter_names_the_opset_problem():
    X, y = _blobs()
    proto = _export_onnx(_trained_mlp(X, y), _tmp_path("opset13.onnx"), opset=13)
    with pytest.raises(ValueError, match="opset 14 only"):
        ONNXFHEAdapter(proto).fit(X, y)


def _tmp_path(name: str):
    import pathlib
    import tempfile

    return pathlib.Path(tempfile.mkdtemp()) / name


# --------------------------------------------------------------- API drift
def test_brevitas_compile_does_not_take_import_qat():
    """The plan's `import_qat=True` is the pre-1.9 signature; the adapter must not send it."""
    import inspect

    from concrete.ml.torch.compile import compile_brevitas_qat_model

    parameters = inspect.signature(compile_brevitas_qat_model).parameters
    assert "import_qat" not in parameters
    assert "rounding_threshold_bits" in parameters


def test_ciphertext_format_is_refused_with_a_pointer_to_phase_7():
    X, y = _blobs()
    estimator = TorchPTQAdapter(_trained_mlp(X, y), n_bits=6).fit(X, y)
    with pytest.raises(ValueError, match="Phase 7"):
        estimator.compile(X, ciphertext_format="tfhe-rs")


def test_unfitted_or_uncompiled_modes_are_loud():
    X, y = _blobs()
    estimator = BrevitasQATClassifier(n_bits=4)
    with pytest.raises(RuntimeError, match="not fitted"):
        estimator.predict(X)
    estimator.fit(X, y)
    with pytest.raises(RuntimeError, match="needs a compiled circuit"):
        estimator.predict(X, fhe="simulate")
    with pytest.raises(ValueError, match="fhe must be"):
        estimator.predict(X, fhe="banana")


def test_ptq_adapter_requires_a_module():
    X, y = _blobs()
    with pytest.raises(ValueError, match="needs a `module`"):
        TorchPTQAdapter().fit(X, y)


def test_task_resolution_is_explicit_and_overridable():
    X, y = _blobs()
    module = _trained_mlp(X, y)
    auto = TorchPTQAdapter(module, n_bits=6).fit(X, y)
    assert auto._estimator_type == "classifier"      # integer labels, 2 outputs
    forced = TorchPTQAdapter(module, n_bits=6, task="regressor").fit(X, y.astype(float))
    assert forced._estimator_type == "regressor"
    with pytest.raises(ValueError, match="task must be"):
        TorchPTQAdapter(module, task="clustering").fit(X, y)


# ---------------------------------------------------------------- hybrid
def test_hybrid_models_are_refused_with_the_phase_6_reason():
    """`HybridFHEModel` is a runtime construct, not a terminal estimator."""

    class HybridFHEModel:  # stand-in with the same shape as concrete's class
        def compile_model(self, *args, **kwargs):
            return None

    with pytest.raises(UnsupportedEstimatorError) as error:
        check_fhe_estimator(HybridFHEModel())
    message = str(error.value)
    assert "Phase 6" in message
    assert "HybridFHEModel" in EXCLUDED_ESTIMATORS


# ------------------------------------------------------------------ search space
def test_adapter_space_widens_rounding_but_keeps_defaults():
    adapter_space = FHEParameterSpace.for_adapters()
    assert adapter_space.rounding_bits == (None, 4, 6)
    assert fhe_domains(adapter_space)["fhe_rounding_bits"].items == [None, 4, 6]
    # The sklearn default stays narrow: widening must be a deliberate act.
    assert FHEParameterSpace().rounding_bits == (None,)


# ------------------------------------------------------------------- Tier 2
@pytest.mark.fhe_execute
def test_encrypted_execution_of_a_small_mlp_matches_simulation():
    """Encrypted round-trip for a PBS-bearing QAT MLP, at the largest bit width that fits CI.

    Keygen cost is dominated by the keyset dimension, which scales roughly tenfold per
    quantisation bit for rounding-threshold MLPs (measured on the dev host, 4→8→2, N=2 rows):

    ======  ===================  ============
    n_bits  peak RSS             keygen time
    ======  ===================  ============
         2      0.79 GB            0.8 s
         3      2.11 GB            3.2 s
         4     21.48 GB           47.9 s
    ======  ===================  ============

    ``n_bits=4`` therefore cannot run on the 7 GB GitHub-hosted runners (the Docker images
    job was OOM-killed on exactly this test, exit 137); CI pins ``n_bits=3`` and keeps N=2
    rows because keygen is still Tier-2 expensive. Tree/linear circuits are unaffected —
    their evaluation keys are tens of MB at any bit width.
    """
    X, y = _blobs(n=20)
    estimator = BrevitasQATClassifier(n_bits=3, epochs=30, hidden=8, random_state=0)
    pipeline = _pipeline(estimator).fit(X, y)
    pipeline.compile(X)

    simulated = pipeline.predict_simulate(X[:2])
    encrypted = pipeline.predict_fhe(X[:2])
    np.testing.assert_array_equal(encrypted, simulated)


# --------------------------------------------------------------- reproducibility
def _state_dict(estimator):
    return {
        key: value.detach().cpu().numpy()
        for key, value in estimator.module_.state_dict().items()
    }


def test_qat_training_is_reproducible_within_one_process():
    """The same config must land on the same weights, whatever ran before it.

    Regression: the seed was applied inside ``_train`` — *after* the Brevitas module had
    been constructed — so weight initialisation depended on how much global RNG the process
    had consumed. Two identical fits disagreed on 39 of 175 labels on a 700×8 toy set.
    """
    X, y = _blobs(n=60)
    first = _pipeline(
        BrevitasQATClassifier(n_bits=4, epochs=15, hidden=8, random_state=3)
    ).fit(X, y)
    # Burn global RNG between the two fits: that is what made the bug visible.
    torch.rand(97)
    second = _pipeline(
        BrevitasQATClassifier(n_bits=4, epochs=15, hidden=8, random_state=3)
    ).fit(X, y)

    left, right = _state_dict(first.fhe_estimator), _state_dict(second.fhe_estimator)
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=f"weight {key} differs")
    np.testing.assert_array_equal(first.predict_clear(X), second.predict_clear(X))


def test_a_different_seed_still_produces_a_different_network():
    """Guards the fix above against a degenerate one: if seeding froze init, this fails."""
    X, y = _blobs(n=60)
    left = _pipeline(BrevitasQATClassifier(n_bits=4, epochs=5, hidden=8, random_state=1)).fit(X, y)
    right = _pipeline(BrevitasQATClassifier(n_bits=4, epochs=5, hidden=8, random_state=2)).fit(X, y)
    left_weights, right_weights = _state_dict(left.fhe_estimator), _state_dict(right.fhe_estimator)
    assert any(
        not np.array_equal(left_weights[key], right_weights[key]) for key in left_weights
    )
