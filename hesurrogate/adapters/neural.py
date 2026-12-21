"""PyTorch, Brevitas-QAT and ONNX adapters (implementation plan §2 Phase 1.3).

The sklearn catalogue (``hesurrogate.adapters.catalog``) covers
``concrete.ml.sklearn``. This module covers the other three routes into a circuit:

===================================  ==================================================
adapter                              compiles with
===================================  ==================================================
:class:`TorchPTQAdapter`             ``compile_torch_model`` (post-training quantisation)
:class:`BrevitasQATClassifier` /     ``compile_brevitas_qat_model`` (quantisation-aware
:class:`BrevitasQATRegressor`        training, bits chosen during training)
:class:`ONNXFHEAdapter`              ``compile_onnx_model``
===================================  ==================================================

All three are ordinary scikit-learn estimators **and** satisfy the terminal-estimator
contract the split pipeline enforces (``fit``, ``compile``, ``predict(..., fhe=...)``,
``is_compiled``, ``fhe_circuit``), so they drop into ``SplitFHEPipeline`` exactly like a
catalogue estimator. They are the *only* estimators for which
``rounding_threshold_bits`` is reachable: ``concrete.ml.sklearn``'s ``compile()`` has no
such parameter, the ``compile_*`` helpers in ``concrete.ml.torch`` do. Use
:meth:`hesurrogate.core.search_space.FHEParameterSpace.for_adapters` to widen the search
space accordingly.

API drift found on concrete-ml 1.9 (measured, not assumed)
----------------------------------------------------------
* ``compile_brevitas_qat_model`` has **no** ``import_qat`` argument — the plan's
  ``compile_brevitas_qat_model(..., import_qat=True)`` is the pre-1.9 signature. The 1.9
  helper takes ``n_bits=None`` and reuses the model's own Brevitas bit-widths.
* ``compile_onnx_model`` **rejects an ONNX model whose opset is not 14**
  (``AssertionError: ONNX version must be 14 but it is 13``). :class:`ONNXFHEAdapter`
  checks the opset and says so instead of letting the assertion escape from inside MLIR.
* ``HybridFHEModel`` is *not* an estimator: it exposes ``compile_model``/``forward``/
  ``init_client`` and executes each remote module through a server address. That makes it a
  Phase 6 runtime construct, not a terminal step — see the rejection text added to
  ``EXCLUDED_ESTIMATORS``.

Plaintext vs simulated vs encrypted
-----------------------------------
``predict(X)``/``predict(X, fhe="disable")`` runs the **unquantised** model (torch module,
or ONNX Runtime session). ``fhe="simulate"`` runs the compiled circuit's simulation and
``fhe="execute"`` runs encrypted inference; both require :meth:`compile` first. The three
are reported separately everywhere (`predict_clear`, `predict_simulate`, `predict_fhe`),
per AGENTS.md invariant 3.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

__all__ = [
    "ADAPTERS",
    "BrevitasQATClassifier",
    "BrevitasQATMLP",
    "BrevitasQATRegressor",
    "ONNXFHEAdapter",
    "TorchPTQAdapter",
    "get_neural_estimator",
    "list_neural_estimators",
]

#: ONNX opset accepted by ``compile_onnx_model`` on concrete-ml 1.9 (measured).
_SUPPORTED_ONNX_OPSET = 14


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch ships with concrete-ml 1.9
        raise ImportError(
            "the neural adapters need PyTorch, which concrete-ml 1.9 installs as a hard "
            "dependency: pip install 'concrete-ml==1.9.0'."
        ) from exc
    return torch


class BrevitasQATMLP:
    """Default Brevitas QAT network.

    ``QuantIdentity → QuantLinear → ReLU → QuantIdentity → QuantLinear``.

    A class rather than a factory so it can be imported lazily (``brevitas`` is only
    imported inside :meth:`__new__` and :meth:`forward`) and so a caller can subclass it.

    Args:
        input_dim: Number of input features.
        hidden: Hidden width.
        output_dim: 2 for binary classification, ``n_classes`` for multiclass, 1 for
            regression.
        bit_width: Brevitas bit-width for the quantisers and weights.
    """

    def __new__(cls, input_dim: int, hidden: int = 16, output_dim: int = 2, bit_width: int = 4):
        torch = _require_torch()
        try:
            import brevitas.quant as brevitas_quant
            from brevitas.nn import QuantIdentity, QuantLinear
        except ImportError as exc:  # pragma: no cover - brevitas ships with concrete-ml
            raise ImportError(
                "Brevitas is required for the QAT adapters: pip install "
                "'concrete-ml==1.9.0' (it declares brevitas)."
            ) from exc

        class _MLP(torch.nn.Module):
            """Quantisation-aware MLP, built with Brevitas layers."""

            def __init__(self) -> None:
                super().__init__()
                self.quant_in = QuantIdentity(
                    act_quant=brevitas_quant.Int8ActPerTensorFloat, bit_width=bit_width
                )
                self.fc1 = QuantLinear(input_dim, hidden, bias=True, weight_bit_width=bit_width)
                self.act = QuantIdentity(
                    act_quant=brevitas_quant.Int8ActPerTensorFloat, bit_width=bit_width
                )
                self.fc2 = QuantLinear(hidden, output_dim, bias=True, weight_bit_width=bit_width)

            def forward(self, x):
                return self.fc2(self.act(torch.relu(self.fc1(self.quant_in(x)))))

        return _MLP()


class _NeuralFHEAdapter(BaseEstimator):
    """Shared plumbing: numpy in, ``fhe=`` modes, compiled circuit, telemetry-safe state.

    Args:
        module: A pre-trained PyTorch ``nn.Module`` (PTQ), a Brevitas ``nn.Module`` (QAT) or
            an ``onnx.ModelProto`` (ONNX). ``None`` lets the QAT adapters build and train
            :class:`BrevitasQATMLP` during ``fit``.
        n_bits: Quantisation bit-width passed to the compile helper. ``None`` keeps the
            Brevitas model's own widths (QAT only).
        rounding_bits: Accumulator rounding width (``rounding_threshold_bits``). ``None``
            disables it. **Adapters only** — the sklearn catalogue cannot accept this.
        rounding_method: ``"approximate"`` (faster) or ``"exact"``.
        p_error, global_p_error: PBS error budget; mutually exclusive.
        device: Compilation device (``"cpu"``/``"cuda"``).
        calibration_rows: Cap on how many rows of the compile inputset are handed to the
            compiler. ``None`` uses all of them.
        epochs, learning_rate, batch_size, random_state: Training controls for the QAT
            adapters (ignored by PTQ/ONNX, which never train).
        input_dim, hidden: Default-architecture size for the QAT adapters when ``module`` is
            ``None``.

    Attributes (after ``fit``):
        module_: The torch module in use (``None`` for the ONNX adapter).
        n_features_in_: Width of the transformed feature array.
        classes_: Class labels (classifiers only).
        quantized_module_: The compiled ``concrete.ml.quantization.QuantizedModule``.
        fhe_circuit_: The compiled circuit.
    """

    #: State keys that cannot be persisted in a bundle (rebuilt lazily on load).
    _bundle_state_excludes: tuple[str, ...] = ()

    #: These adapters' ``fhe="disable"`` path is the *float* forward pass
    #: (``_plaintext_output``), not the quantised graph — unlike concrete-ml's
    #: sklearn wrappers, whose ``disable`` mode still quantises.
    plaintext_is_unquantized: bool = True

    def __init__(
        self,
        module: Any = None,
        *,
        task: str = "auto",
        n_bits: int | None = 8,
        rounding_bits: int | None = None,
        rounding_method: str = "approximate",
        p_error: float | None = None,
        global_p_error: float | None = None,
        device: str = "cpu",
        calibration_rows: int | None = 100,
        epochs: int = 100,
        learning_rate: float = 0.05,
        batch_size: int | None = None,
        random_state: int | None = 0,
        input_dim: int | None = None,
        hidden: int = 16,
    ) -> None:
        self.module = module
        self.task = task
        self.n_bits = n_bits
        self.rounding_bits = rounding_bits
        self.rounding_method = rounding_method
        self.p_error = p_error
        self.global_p_error = global_p_error
        self.device = device
        self.calibration_rows = calibration_rows
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        self.input_dim = input_dim
        self.hidden = hidden

    # ----------------------------------------------------------------- task type
    @property
    def _estimator_type(self) -> str | None:
        """``"classifier"``/``"regressor"``, resolved at fit time.

        sklearn reads this attribute to decide which mixin behaviour applies, and the
        wrappers are generic: the same ``TorchPTQAdapter`` wraps a classifier MLP or a
        regression MLP. The concrete QAT subclasses pin it with a class attribute; the
        generic adapters resolve it from ``task`` (``"auto"`` by default) and the target
        dtype, which is documented because it is a heuristic.
        """
        return getattr(self, "_resolved_task_", None)

    def _resolve_task(self, y: Any) -> str:
        requested = str(self.task or "auto").lower()
        if requested in {"classifier", "regressor"}:
            return requested
        if requested != "auto":
            raise ValueError(f"task must be 'auto', 'classifier' or 'regressor'; got {self.task!r}")
        if y is None:
            return "regressor"
        values = np.asarray(y)
        if values.dtype.kind in "iu" and np.unique(values).size > 1:
            return "classifier"
        return "regressor"

    # --------------------------------------------------------------- compilation
    @property
    def output_dim(self) -> int:
        """Number of raw model outputs."""
        if self._estimator_type == "regressor":
            return 1
        classes = getattr(self, "classes_", None)
        return 2 if classes is None or len(classes) <= 2 else len(classes)

    def _inputset(self, X: Any):
        """Rows handed to the compile helper, as a float32 torch tensor."""
        torch = _require_torch()
        array = np.asarray(X, dtype=np.float32)
        if self.calibration_rows is not None:
            array = array[: int(self.calibration_rows)]
        return torch.tensor(array)

    def compile(
        self,
        X: Any,
        *,
        p_error: float | None = None,
        global_p_error: float | None = None,
        rounding_threshold_bits: dict[str, Any] | int | None = None,
        configuration: Any = None,
        ciphertext_format: Any = None,
        artifacts: Any = None,
        show_mlir: bool = False,
        verbose: bool = False,
        device: str | None = None,
    ) -> Any:
        """Compile the quantised graph; returns the circuit and stores ``quantized_module_``.

        The keyword arguments mirror ``SplitFHEPipeline.compile`` so the split pipeline can
        drive this adapter exactly like a catalogue estimator. Explicit arguments win over
        the constructor values, and ``rounding_threshold_bits`` is the one knob that reaches
        the circuit here but not for sklearn estimators.
        """
        if ciphertext_format is not None and str(ciphertext_format) not in {"concrete", "None"}:
            raise ValueError(
                f"ciphertext_format={ciphertext_format!r} is not available for the torch/ONNX "
                "adapters on concrete-ml 1.9; TFHE-rs interop is Phase 7."
            )
        rounding = rounding_threshold_bits
        if rounding is None and self.rounding_bits is not None:
            rounding = {"n_bits": int(self.rounding_bits), "method": self.rounding_method}

        quantized = self._compile_quantized(
            X,
            n_bits=self.n_bits,
            rounding_threshold_bits=rounding,
            p_error=p_error if p_error is not None else self.p_error,
            global_p_error=(
                global_p_error if global_p_error is not None else self.global_p_error
            ),
            configuration=configuration,
            artifacts=artifacts,
            show_mlir=show_mlir,
            verbose=verbose,
            device=device or self.device,
        )
        self.quantized_module_ = quantized
        self.fhe_circuit_ = quantized.fhe_circuit
        self.compile_params_ = {
            "n_bits": self.n_bits,
            "rounding_threshold_bits": rounding,
            "p_error": p_error if p_error is not None else self.p_error,
            "global_p_error": global_p_error if global_p_error is not None else self.global_p_error,
            "device": device or self.device,
        }
        return self.fhe_circuit_

    def _compile_quantized(self, X: Any, **kwargs: Any):  # pragma: no cover - overridden
        raise NotImplementedError

    # ------------------------------------------------------------------- contract
    @property
    def is_compiled(self) -> bool:
        """Whether a circuit exists for the current model."""
        return getattr(self, "fhe_circuit_", None) is not None

    @property
    def fhe_circuit(self) -> Any:
        """The compiled circuit (``None`` before :meth:`compile`)."""
        return getattr(self, "fhe_circuit_", None)

    # ---------------------------------------------------------------------- fit
    def fit(self, X, y=None):
        """Record the feature width; train the QAT network when it has to be built."""
        array = np.asarray(X, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"the neural adapters need a 2-D feature array, got {array.shape}")
        self.n_features_in_ = int(array.shape[1])
        self.input_dim_ = int(self.input_dim or self.n_features_in_)
        self.fhe_circuit_ = None
        self.quantized_module_ = None
        self._resolved_task_ = self._resolve_task(y)

        if self._estimator_type == "classifier":
            self.classes_ = (
                np.unique(y) if y is not None else np.arange(self._default_output_dim())
            )

        target = None
        if y is not None:
            target = np.asarray(y)
        self.module_ = self._prepare_module(array, target)
        return self

    def _default_output_dim(self) -> int:
        return 1 if self._estimator_type == "regressor" else 2

    def _prepare_module(self, X: np.ndarray, y: np.ndarray | None):
        """Return the torch module to use, building and training it when needed."""
        if self.module is not None:
            module = self.module
            if hasattr(module, "eval"):
                module.eval()
            return module
        raise ValueError(
            f"{type(self).__name__} needs a `module`: give it a trained PyTorch/Brevitas "
            "model (TorchPTQAdapter, ONNXFHEAdapter) — only the QAT adapters build and train "
            "a default network themselves."
        )

    # ---------------------------------------------------------------- training
    def _train(self, module, X: np.ndarray, y: np.ndarray) -> None:
        """Plain float training of a Brevitas module (QAT: the quantisers are in the graph)."""
        torch = _require_torch()
        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
        features = torch.tensor(np.asarray(X, dtype=np.float32))
        if self._estimator_type == "classifier":
            labels = torch.tensor(np.asarray(y, dtype=np.int64))
            loss_fn = torch.nn.CrossEntropyLoss()
        else:
            labels = torch.tensor(np.asarray(y, dtype=np.float32)).reshape(-1, 1)
            loss_fn = torch.nn.MSELoss()

        optimizer = torch.optim.Adam(module.parameters(), lr=float(self.learning_rate))
        batch = int(self.batch_size or len(features))
        n_rows = len(features)
        for _ in range(int(self.epochs)):
            permutation = torch.randperm(n_rows)
            for start in range(0, n_rows, batch):
                index = permutation[start : start + batch]
                optimizer.zero_grad()
                loss = loss_fn(module(features[index]), labels[index])
                loss.backward()
                optimizer.step()
        module.eval()

    # --------------------------------------------------------------- prediction
    def predict(self, X, fhe: str = "disable"):
        """Predict: plaintext by default; ``simulate``/``execute`` need a compiled circuit."""
        return self._decode(self._raw_output(X, fhe))

    def predict_proba(self, X, fhe: str = "disable"):
        """Class probabilities (classifiers only), softmax over the raw outputs."""
        if self._estimator_type != "classifier":
            raise AttributeError(f"{type(self).__name__} is a regressor: it has no predict_proba")
        raw = np.asarray(self._raw_output(X, fhe), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        if raw.shape[1] == 1:
            # A single logit: two-class probabilities without inventing a second class.
            positive = 1.0 / (1.0 + np.exp(-raw[:, 0]))
            return np.column_stack([1.0 - positive, positive])
        return np.asarray(self._softmax(raw), dtype=np.float64)

    def _raw_output(self, X: Any, fhe: str = "disable") -> np.ndarray:
        """The model's raw outputs for a mode — the single place the mode is resolved."""
        mode = "disable" if fhe is None else str(fhe)
        if mode == "disable":
            return np.asarray(self._plaintext_output(X), dtype=np.float64)
        if mode in {"simulate", "execute"}:
            self._require_compiled(mode)
            return np.asarray(
                self.quantized_module_.forward(np.asarray(X, dtype=np.float32), fhe=mode),
                dtype=np.float64,
            )
        raise ValueError(f"fhe must be 'disable', 'simulate' or 'execute'; got {fhe!r}")

    def _softmax(self, scores: np.ndarray) -> np.ndarray:
        shifted = scores - scores.max(axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)

    def _plaintext_output(self, X: Any) -> np.ndarray:
        """Unquantised forward pass (the ``fhe="disable"`` claim)."""
        raise NotImplementedError  # pragma: no cover - subclass responsibility

    def _decode(self, raw: np.ndarray) -> np.ndarray:
        """Raw outputs -> labels (classifier) or values (regressor)."""
        raw = np.asarray(raw)
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        if self._estimator_type == "regressor":
            return raw[:, 0].astype(np.float64)
        classes = getattr(self, "classes_", np.arange(raw.shape[1]))
        index = np.argmax(raw, axis=1) if raw.shape[1] > 1 else (raw[:, 0] > 0).astype(int)
        return np.asarray(classes)[index]

    def _require_compiled(self, action: str) -> None:
        if not self.is_compiled:
            raise RuntimeError(
                f"{type(self).__name__}.predict(fhe={action!r}) needs a compiled circuit. "
                "Call compile(X_calibration) first — simulation replays the compiled "
                "circuit on concrete-ml 1.9."
            )


class TorchPTQAdapter(_NeuralFHEAdapter):
    """Wrap a pre-trained PyTorch module and compile it with post-training quantisation.

    ``fit`` records the feature width and puts the module in evaluation mode; it never
    trains (a PTQ model arrives already trained). ``predict(X)`` runs the float module;
    ``predict(X, fhe="simulate")`` runs the compiled circuit's simulation.
    """

    def _plaintext_output(self, X: Any) -> np.ndarray:
        torch = _require_torch()
        module = getattr(self, "module_", None) or self._prepare_module(
            np.asarray(X, dtype=np.float32), None
        )
        with torch.no_grad():
            output = module(torch.tensor(np.asarray(X, dtype=np.float32)))
        return np.asarray(output.detach().cpu().numpy(), dtype=np.float64)

    def _compile_quantized(self, X, **kwargs):
        from concrete.ml.torch.compile import compile_torch_model

        module = getattr(self, "module_", None)
        if module is None:
            raise ValueError("TorchPTQAdapter.compile needs a fitted (or supplied) `module`.")
        return compile_torch_model(module, self._inputset(X), **kwargs)


class _BrevitasQATAdapter(_NeuralFHEAdapter):
    """Shared QAT plumbing: build/train :class:`BrevitasQATMLP`, compile with Brevitas bits."""

    def _prepare_module(self, X: np.ndarray, y: np.ndarray | None):
        if self.module is not None:
            module = self.module
            if hasattr(module, "eval"):
                module.eval()
            return module
        if y is None:
            raise ValueError(
                f"{type(self).__name__} builds its network in fit(), which needs y: pass the "
                "training labels, or supply a pre-trained Brevitas module via `module`."
            )
        bit_width = int(self.n_bits or 4)
        # Seed *before* the module is constructed: Brevitas initialises quantiser scales and
        # torch initialises weights from the global RNG, so seeding only inside `_train`
        # (after construction) makes the same config land on different weights depending on
        # how much RNG the process consumed earlier. Measured: two identical fits in one
        # process disagreed on 39 of 175 labels before this line was moved.
        torch = _require_torch()
        if self.random_state is not None:
            torch.manual_seed(int(self.random_state))
        module = BrevitasQATMLP(
            input_dim=int(self.input_dim or X.shape[1]),
            hidden=int(self.hidden),
            output_dim=self._default_output_dim(),
            bit_width=bit_width,
        )
        self._train(module, X, y)
        return module

    def _plaintext_output(self, X: Any) -> np.ndarray:
        torch = _require_torch()
        module = getattr(self, "module_", None)
        if module is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit(X, y) first.")
        with torch.no_grad():
            output = module(torch.tensor(np.asarray(X, dtype=np.float32)))
        return np.asarray(output.detach().cpu().numpy(), dtype=np.float64)

    def _compile_quantized(self, X, **kwargs):
        from concrete.ml.torch.compile import compile_brevitas_qat_model

        module = getattr(self, "module_", None)
        if module is None:
            raise ValueError(f"{type(self).__name__}.compile needs a fitted module.")
        # concrete-ml 1.9 has no `import_qat` here: passing it is a TypeError. `n_bits=None`
        # keeps the Brevitas model's own widths, which is what QAT trained for.
        return compile_brevitas_qat_model(module, self._inputset(X), **kwargs)


class BrevitasQATClassifier(ClassifierMixin, _BrevitasQATAdapter):
    """Quantisation-aware-training classifier (Brevitas) compiled for FHE.

    ``fit(X, y)`` builds and trains :class:`BrevitasQATMLP` when no ``module`` is supplied,
    then ``compile(X_calibration)`` lowers it with ``compile_brevitas_qat_model``.
    """

    _estimator_type = "classifier"

    def _default_output_dim(self) -> int:
        classes = getattr(self, "classes_", None)
        return 2 if classes is None or len(classes) <= 2 else len(classes)


class BrevitasQATRegressor(RegressorMixin, _BrevitasQATAdapter):
    """Quantisation-aware-training regressor (Brevitas) compiled for FHE."""

    _estimator_type = "regressor"

    def _default_output_dim(self) -> int:
        return 1


class ONNXFHEAdapter(_NeuralFHEAdapter):
    """Wrap an ``onnx.ModelProto`` and compile it with ``compile_onnx_model``.

    The plaintext path uses ONNX Runtime, so ``predict(X)`` before compilation is the
    unquantised ONNX model — not a torch re-implementation that might disagree with it.

    ``compile_onnx_model`` on concrete-ml 1.9 accepts **opset 14 only**; an older model is
    rejected here with the opset it has, rather than failing later inside the compiler.
    """

    def _prepare_module(self, X: np.ndarray, y: np.ndarray | None):
        # An ONNX Runtime session is not picklable and is rebuilt on first prediction.
        self._bundle_state_excludes = ("_onnx_session",)
        proto = self.module
        if proto is None:
            raise ValueError("ONNXFHEAdapter needs an onnx.ModelProto as `module`.")
        opset = _onnx_opset(proto)
        if opset is not None and opset != _SUPPORTED_ONNX_OPSET:
            raise ValueError(
                f"this ONNX model has opset {opset}, and concrete-ml 1.9's "
                f"compile_onnx_model accepts opset {_SUPPORTED_ONNX_OPSET} only "
                "(it asserts `ONNX version must be 14`). Re-export with "
                f"torch.onnx.export(..., opset_version={_SUPPORTED_ONNX_OPSET})."
            )
        return None

    def _plaintext_output(self, X: Any) -> np.ndarray:
        session = getattr(self, "_onnx_session", None)
        if session is None:
            import onnxruntime

            session = onnxruntime.InferenceSession(
                self.module.SerializeToString(), providers=["CPUExecutionProvider"]
            )
            self._onnx_session = session
        spec = session.get_inputs()[0]
        array = np.asarray(X, dtype=np.float32)
        # An exported graph often pins the batch dimension (torch.onnx.export without
        # ``dynamic_axes`` fixes it to the tracing batch). Feed it in chunks of that size
        # instead of failing with an ONNX Runtime dimension error.
        expected = spec.shape[0] if spec.shape else None
        if isinstance(expected, int) and expected > 0 and expected != len(array):
            blocks = [
                np.asarray(session.run(None, {spec.name: array[start : start + expected]})[0])
                for start in range(0, len(array), expected)
            ]
            return np.asarray(np.vstack(blocks), dtype=np.float64)
        output = session.run(None, {spec.name: array})[0]
        return np.asarray(output, dtype=np.float64)

    def _compile_quantized(self, X, **kwargs):
        from concrete.ml.torch.compile import compile_onnx_model

        if self.module is None:
            raise ValueError("ONNXFHEAdapter.compile needs an onnx.ModelProto as `module`.")
        return compile_onnx_model(self.module, self._inputset(X).numpy(), **kwargs)


def _onnx_opset(proto: Any) -> int | None:
    """The model's default-domain opset version, or ``None`` when it cannot be read."""
    try:
        for entry in proto.opset_import:
            if entry.domain in {"", "ai.onnx"}:
                return int(entry.version)
    except AttributeError:  # pragma: no cover - defensive: not a ModelProto
        return None
    return None


#: Adapter name -> class, for the search layer and the docs.
ADAPTERS: dict[str, type[_NeuralFHEAdapter]] = {
    "TorchPTQAdapter": TorchPTQAdapter,
    "BrevitasQATClassifier": BrevitasQATClassifier,
    "BrevitasQATRegressor": BrevitasQATRegressor,
    "ONNXFHEAdapter": ONNXFHEAdapter,
}


def list_neural_estimators() -> list[str]:
    """Names of the adapter-backed estimators (the ones that accept rounding control)."""
    return sorted(ADAPTERS)


def get_neural_estimator(name: str, **params: Any) -> _NeuralFHEAdapter:
    """Instantiate an adapter by name, refusing an unknown one by listing the valid set."""
    if name not in ADAPTERS:
        raise ValueError(
            f"{name!r} is not a neural adapter; choose from {list_neural_estimators()}. "
            "The sklearn catalogue's estimators come from "
            "hesurrogate.adapters.catalog.get_fhe_estimator instead."
        )
    return ADAPTERS[name](**params)
