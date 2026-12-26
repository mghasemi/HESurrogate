"""``SplitFHEPipeline`` — the client/server FHE boundary as executable code.

A FHE deployment is not "a scikit-learn pipeline run on encrypted data". The
transformers in a normal pipeline cannot execute inside a circuit, so every
pipeline is partitioned:

    client side (plaintext, holds the private key)      server side (FHE circuit)
    ──────────────────────────────────────────────      ────────────────────────
    pipeline[:-1]  → imputers, scalers, encoders   →    pipeline[-1] → compiled
    ``client_preprocessor``                             ``fhe_estimator``

This class makes that partition an object with a checked contract rather than a
convention. It subclasses :class:`sklearn.pipeline.Pipeline` on purpose: nested
parameter access (``estimator__n_bits``), ``named_steps``, ``clone``, ``score``
and ``is_classifier`` must all keep working, because Phase 2's
``SurrogateRandomCV``/``EOA`` search drives this object through cross-validation.

Design decisions worth knowing before changing anything here:

* ``predict`` defaults to **clear (plaintext)** predictions — the sklearn meaning.
  Simulated predictions must be requested explicitly (``predict_simulate``), because
  a number obtained by simulation and a number obtained in plaintext are different
  claims and must never be silently interchangeable.
* ``predict_simulate`` requires a compiled circuit (concrete-ml 1.9: simulation
  replays the compiled circuit). Calling it earlier raises with the exact fix.
* ``compile`` is the only method that touches plaintext calibration data and turns
  it into circuit parameters; it records a fingerprint of the calibration inputset
  so a bundle can later prove which data shaped the circuit (Phase 4.2).
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Any, Literal

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from hesurrogate.adapters.catalog import (
    EXCLUDED_FAMILIES,
    check_fhe_estimator,
    get_catalog,
)
from hesurrogate.adapters.tfhers import normalise_ciphertext_format, require_tfhe_rs_support

__all__ = [
    "SplitFHEPipeline",
    "FHEPipelineNotCompiledError",
    "FHEBoundaryError",
    "inputset_fingerprint",
    "build_calibration_profile",
]

PredictionMode = Literal["clear", "simulate", "execute"]

#: Minimum number of calibration rows below which ``compile`` warns. Not a hard
#: failure: small tabular problems legitimately calibrate on a few hundred rows.
_MIN_CALIBRATION_ROWS_WARN = 20


class FHEBoundaryError(ValueError):
    """Raised when a pipeline structure violates the client/server partition."""


class FHEPipelineNotCompiledError(RuntimeError):
    """Raised when simulated/encrypted execution is requested before ``compile``."""


class SplitFHEPipeline(Pipeline):
    """A scikit-learn pipeline split at the FHE boundary.

    Args:
        steps: ``[(name, transformer), ..., (name, fhe_estimator)]``. Everything
            except the last step runs **client-side in plaintext**; the last step
            is the **server-side** estimator and must satisfy the Concrete ML
            FHE-compilability contract
            (:func:`hesurrogate.adapters.catalog.check_fhe_estimator`).
        memory: Forwarded to :class:`sklearn.pipeline.Pipeline`.
        verbose: Forwarded to :class:`sklearn.pipeline.Pipeline`.

    Attributes:
        n_features_client_: Number of input features before preprocessing (set by
            ``fit``). It mirrors sklearn's ``n_features_in_``, which is a read-only
            Pipeline property forwarding the first step's record.
        client_feature_names_: Column names when ``X`` was a DataFrame, else ``None``.
            (sklearn's ``feature_names_in_`` is a read-only Pipeline property that
            forwards the first step's record; this attribute is the schema the boundary
            check enforces.)
        n_features_transformed_: Width of the array entering the circuit.
        fhe_inputset_summary_: Per-column min/max of the transformed training data, the
            cheapest possible overflow warning (Phase 3 does the thorough check).
        fhe_circuit_: The compiled circuit (set by ``compile``).
        calibration_n_rows_: Rows of the calibration inputset (set by ``compile``).
        calibration_fingerprint_: SHA-256 of that inputset (set by ``compile``).
        calibration_profile_: Per-feature min/max bounds, quantile sketches and PSI
            reference bins for both raw client and transformed features (set by
            ``compile``); stored inside the bundle's client metadata so the client SDK
            can warn or reject out-of-range inputs before encryption (Phase G3.1).
        compile_params_: Keyword arguments actually used, for manifest round-tripping.
    """

    def __init__(self, steps, *, memory=None, verbose=False):
        super().__init__(steps, memory=memory, verbose=verbose)

    # ------------------------------------------------------------------ structure
    @property
    def client_preprocessor(self) -> Pipeline:
        """The plaintext chain ``pipeline[:-1]`` that runs on the client."""
        return Pipeline(self.steps[:-1])

    @property
    def fhe_estimator(self) -> Any:
        """The terminal, server-side, FHE-compilable estimator."""
        return self.steps[-1][1]

    @property
    def fhe_estimator_name(self) -> str:
        """Name of the terminal step."""
        return self.steps[-1][0]

    @property
    def is_compiled(self) -> bool:
        """Whether a circuit has been compiled for the fitted estimator."""
        estimator = self.steps[-1][1] if self.steps else None
        return bool(getattr(estimator, "is_compiled", False))

    # --------------------------------------------------------------- validation
    def check_fhe_compatibility(self) -> list[str]:
        """Return a list of boundary violations (empty list means valid).

        Unlike :meth:`_validate_boundary` this never raises, so the search layer
        can penalise an invalid candidate instead of crashing (Phase 2.3).
        """
        problems: list[str] = []
        if not self.steps:
            return ["a SplitFHEPipeline needs at least one step"]

        names = [name for name, _ in self.steps]
        if len(names) != len(set(names)):
            problems.append(f"step names must be unique, got {names}")

        for name, step in self.steps[:-1]:
            if step is None or (isinstance(step, str) and step in ("passthrough", "drop")):
                problems.append(
                    f"step {name!r} is {step!r}: a split pipeline cannot skip a preprocessing "
                    "step, because the client and server sides must agree on the feature space"
                )
                continue
            if not hasattr(step, "transform"):
                problems.append(
                    f"step {name!r} ({type(step).__name__}) has no transform(): only the terminal "
                    "step may be a predictor — everything before the boundary must be a transformer"
                )
            if hasattr(step, "compile") and hasattr(step, "fhe_circuit"):
                problems.append(
                    f"step {name!r} is an FHE-compilable estimator but is not the terminal step; "
                    "encrypted execution must be the last step of the pipeline"
                )

        terminal = self.steps[-1][1]
        try:
            check_fhe_estimator(terminal)
        except TypeError as exc:
            problems.append(str(exc))
        return problems

    def _validate_boundary(self) -> None:
        problems = self.check_fhe_compatibility()
        if problems:
            raise FHEBoundaryError(
                "SplitFHEPipeline violates the client/server FHE boundary:\n  - "
                + "\n  - ".join(problems)
            )

    # ---------------------------------------------------------------------- fit
    def fit(self, X, y=None, **fit_params):
        """Fit the plaintext preprocessor, then the estimator on transformed data."""
        self._validate_boundary()

        # `feature_names_in_` is a read-only property inherited from sklearn's
        # Pipeline (it forwards the first step's record), so the schema this class
        # enforces is kept separately.
        self.client_feature_names_ = (
            np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else None
        )
        self.n_features_client_ = int(np.shape(X)[1]) if np.ndim(X) > 1 else 1

        Xt = X
        for name, step in self.steps[:-1]:
            step_params = {
                key.split("__", 1)[1]: value
                for key, value in fit_params.items()
                if key.startswith(f"{name}__")
            }
            if hasattr(step, "fit_transform"):
                Xt = step.fit_transform(Xt, y, **step_params)
            else:  # pragma: no cover - guarded by _validate_boundary
                step.fit(Xt, y, **step_params)
                Xt = step.transform(Xt)

        estimator = self.fhe_estimator
        est_params = {
            key.split("__", 1)[1]: value
            for key, value in fit_params.items()
            if key.startswith(f"{self.fhe_estimator_name}__")
        }
        estimator.fit(Xt, y, **est_params)

        array = np.asarray(Xt, dtype=np.float64)
        self.n_features_transformed_ = array.shape[1]
        # Cheapest overflow pre-check: a feature that is constant on the fit data but
        # varies at inference is the classic source of silent quantisation overflow.
        self.fhe_inputset_summary_ = {
            "min": array.min(axis=0).tolist(),
            "max": array.max(axis=0).tolist(),
            "n_rows": int(array.shape[0]),
        }
        self.fhe_circuit_ = None
        return self

    # ---------------------------------------------------------------- transform
    def _transform(self, X):
        """Apply the client-side chain, enforcing the fitted feature schema.

        sklearn's ``Pipeline`` has no reusable transform helper — ``predict`` and
        ``score`` inline the ``steps[:-1]`` loop — so the loop is spelled out here.
        """
        check_is_fitted(self, attributes=["n_features_client_"])
        self._check_feature_names(X)
        transformed = X
        for _, _, step in self._iter(with_final=False):
            transformed = step.transform(transformed)
        return transformed

    def _check_feature_names(self, X) -> None:
        expected = getattr(self, "client_feature_names_", None)
        if expected is None or not hasattr(X, "columns"):
            return
        actual = np.asarray(X.columns, dtype=object)
        if list(actual) != list(expected):
            raise ValueError(
                "Column mismatch at the client side of the FHE boundary. "
                f"Expected (in order) {list(expected)}, got {list(actual)}. "
                "The client encrypts features in the order the circuit was trained on; "
                "reordering them silently changes what the server computes."
            )

    def fit_transform(self, X, y=None, **fit_params):
        """Fit, then return the transformed features that enter the circuit.

        Not a scikit-learn transformer hook: a split pipeline has no single
        feature space to expose, so this returns the *client-side* output.
        """
        self.fit(X, y, **fit_params)
        return self._transform(X)

    def calibration_inputset(self, X) -> np.ndarray:
        """Transform ``X`` into the array a circuit would consume (plaintext).

        This is what Phase 3's ``FHECompilerStage`` calibrates on and what the
        fingerprint in :meth:`compile` hashes.
        """
        return np.asarray(self._transform(X), dtype=np.float64)

    # ---------------------------------------------------------------- prediction
    def _float_estimator(self):
        """The unquantised estimator, when this terminal step exposes one.

        concrete-ml's sklearn wrappers keep the fitted scikit-learn model on
        ``sklearn_model`` and execute it for a genuine float prediction; the
        neural adapters declare ``plaintext_is_unquantized`` because their
        ``fhe="disable"`` path *is* the float module. Anything else has no float
        path at all (e.g. a compiled ONNX session), and saying so is better than
        returning a quantised number under a float label.
        """
        estimator = self.fhe_estimator
        model = getattr(estimator, "sklearn_model", None)
        if model is not None and hasattr(model, "predict"):
            return model
        if getattr(estimator, "plaintext_is_unquantized", False):
            return estimator
        raise AttributeError(
            f"{type(estimator).__name__} exposes no unquantised prediction path. "
            "concrete.ml.sklearn estimators keep it on `sklearn_model`; the HESurrogate "
            "neural adapters set `plaintext_is_unquantized`. Use `predict_clear` for the "
            "quantised graph executed with FHE disabled."
        )

    def has_float_path(self) -> bool:
        """Whether :meth:`predict_float` can answer for this terminal estimator."""
        try:
            self._float_estimator()
        except AttributeError:
            return False
        return True

    def _float_input(self, X):
        """Transformed input in the representation the float model was fitted on.

        concrete-ml is not uniform here: linear/GLM estimators fit their
        ``sklearn_model`` on the **raw** transformed features, while tree estimators
        quantise first and fit on those snapped values (verified in
        ``concrete/ml/sklearn/base.py``). Which one applies is decided by measurement —
        whichever representation reproduces ``predict_clear`` — and the choice is
        returned so a report can state it instead of implying a uniform "float" model.

        Returns:
            ``(inputs, representation)`` where ``inputs`` is ready for the float model.
        """
        model = self._float_estimator()
        transformed = self._transform(X)
        if model is self.fhe_estimator or not hasattr(self.fhe_estimator, "quantize_input"):
            return transformed, "raw features"
        snapped_input = self.fhe_estimator.quantize_input(transformed)
        clear = self.fhe_estimator.predict(transformed, fhe="disable")
        if _prediction_distance(model.predict(transformed), clear) <= _prediction_distance(
            model.predict(snapped_input), clear
        ):
            return transformed, "raw features"
        return snapped_input, "quantised input features"

    def float_representation(self, X) -> str:
        """Which input representation the float reference uses for these rows.

        Args:
            X: A small, representative client-side sample.

        Returns:
            ``"raw features"``, ``"quantised input features"``, or (for estimators
            whose plaintext path is the float module) ``"raw features"``.
        """
        return self._float_input(X)[1]

    def predict_clear(self, X):
        """In-the-clear prediction: the **quantised** graph with FHE disabled.

        This is Concrete's ``fhe="disable"`` mode — quantisation is already applied,
        no circuit and no encryption are involved. For the unquantised float model
        use :meth:`predict_float`; the two differ by everything the circuit's
        quantisation and PBS noise do to the decision boundary, which is what the
        Phase 5 fidelity report measures.
        """
        return self.fhe_estimator.predict(self._transform(X), fhe="disable")

    def predict_proba_clear(self, X):
        """In-the-clear class probabilities: quantised graph, FHE disabled."""
        return self._predict_proba_with(self._transform(X), "disable")

    def predict_float(self, X):
        """Unquantised prediction from the underlying float estimator (plaintext).

        Args:
            X: Raw client-side features.

        Returns:
            The float model's predictions, evaluated on the representation it was
            fitted on (see :meth:`float_representation`).

        Raises:
            AttributeError: If the terminal estimator exposes no float path
                (:meth:`has_float_path` answers that without raising).
        """
        model = self._float_estimator()
        inputs, _ = self._float_input(X)
        if model is self.fhe_estimator:
            return model.predict(inputs, fhe="disable")
        return model.predict(inputs)

    def predict_proba_float(self, X):
        """Unquantised class probabilities (classifiers only)."""
        model = self._float_estimator()
        inputs, _ = self._float_input(X)
        if model is self.fhe_estimator:
            return model.predict_proba(inputs, fhe="disable")
        return model.predict_proba(inputs)

    def _require_compiled(self, action: str):
        if not self.is_compiled:
            raise FHEPipelineNotCompiledError(
                f"{action} needs a compiled circuit, and this pipeline has none yet. "
                "In concrete-ml 1.9 simulation replays the compiled circuit, so compile it "
                "first with plaintext calibration data:\n"
                "    pipeline.fit(X_train, y_train)\n"
                "    pipeline.compile(X_calibration)          # e.g. X_train or a holdout\n"
                "    pipeline.predict_simulate(X_test)\n"
                "Get exact encrypted results only after keygen on the client side "
                '(Phase 6): circuit.keygen() then predict(..., fhe="execute").'
            )

    def predict_simulate(self, X):
        """Quantised prediction with PBS noise, without encryption."""
        self._require_compiled("predict_simulate")
        return self.fhe_estimator.predict(self._transform(X), fhe="simulate")

    def predict_fhe(self, X):
        """Encrypted execution (requires a compiled circuit *and* generated keys)."""
        self._require_compiled("predict_fhe")
        return self.fhe_estimator.predict(self._transform(X), fhe="execute")

    def predict_proba(self, X):
        """In-the-clear class probabilities (quantised graph; see :meth:`predict`)."""
        return self._predict_proba_with(self._transform(X), "disable")

    def predict(self, X, fhe: PredictionMode | None = None):
        """Predict, defaulting to the in-the-clear quantised graph.

        Args:
            X: Raw features, exactly as the client side expects them.
            fhe: ``None``/"clear" (default) → the quantised graph with FHE disabled
                (Concrete's ``fhe="disable"``); "simulate" → quantised circuit
                simulation (needs ``compile``); "execute" → encrypted execution
                (needs ``compile`` + keygen). Use :meth:`predict_float` for the
                unquantised reference model.

        Returns:
            np.ndarray of predictions.
        """
        mode = "clear" if fhe is None else fhe
        if mode == "clear":
            return self.predict_clear(X)
        if mode == "simulate":
            return self.predict_simulate(X)
        if mode == "execute":
            return self.predict_fhe(X)
        raise ValueError(f"fhe must be one of 'clear', 'simulate', 'execute'; got {fhe!r}")

    def predict_proba_with(self, X, fhe: PredictionMode = "clear"):
        """Class probabilities for a chosen execution mode."""
        mode = "disable" if fhe == "clear" else fhe
        return self._predict_proba_with(self._transform(X), mode)

    def _predict_proba_with(self, Xt, mode: str):
        if not hasattr(self.fhe_estimator, "predict_proba"):
            raise AttributeError(
                f"{type(self.fhe_estimator).__name__} has no predict_proba — it is a regressor, "
                "not a classifier."
            )
        if mode != "disable":
            self._require_compiled(f"predict_proba(fhe={mode!r})")
        return self.fhe_estimator.predict_proba(Xt, fhe=mode)

    # -------------------------------------------------------------- compilation
    def compile(
        self,
        X_calibration,
        *,
        p_error: float | None = None,
        global_p_error: float | None = None,
        rounding_threshold_bits: dict[str, Any] | None = None,
        configuration: Any = None,
        ciphertext_format: Any = None,
        artifacts: Any = None,
        show_mlir: bool = False,
        verbose: bool = False,
        device: str = "cpu",
        allow_unmeasured_tfhe_rs: bool = False,
    ):
        """Lower the quantised op-graph into an FHE circuit.

        Args:
            X_calibration: **Plaintext** rows whose transformed features define the
                circuit's input bounds. Use a representative slice of real data — a
                too-narrow inputset is the main cause of silent integer overflow at
                inference time.
            p_error: Per-PBS error probability. Mutually exclusive with
                ``global_p_error`` (enforced by Concrete ML).
            global_p_error: Whole-circuit error probability. Not honoured in
                simulation mode (concrete-ml sets it to 0 there).
            rounding_threshold_bits: Accumulator rounding, e.g.
                ``{"n_bits": 6, "method": "approximate"}``. **Only available when the
                terminal estimator's own ``compile()`` accepts it** — which is true for
                the torch/Brevitas/ONNX adapters, and false for every
                ``concrete.ml.sklearn`` estimator on concrete-ml 1.9 (their ``compile``
                signature is ``configuration, ciphertext_format, artifacts, show_mlir,
                p_error, global_p_error, verbose, device``). Passing it here for an
                sklearn estimator raises with that explanation rather than surfacing a
                bare ``TypeError`` from inside Concrete.
            configuration: A ``concrete.fhe.Configuration``; mutually exclusive with
                the explicit ``p_error``/``global_p_error`` knobs.
            ciphertext_format: ``"concrete"`` (default) or ``"tfhe-rs"``. The radix format is
                **refused by default** on the concrete-python 2.10 pin: the circuit compiles but
                cannot be simulated, scored or executed (see
                :mod:`hesurrogate.adapters.tfhers` for the measurements).
            artifacts: ``concrete.fhe.DebugArtifacts`` to capture MLIR/graph dumps.
            show_mlir: Print the MLIR during compilation.
            verbose: Print compilation information.
            device: ``"cpu"`` or ``"cuda"`` (compilation device, not execution).
            allow_unmeasured_tfhe_rs: Bypass the *stack* refusal for ``ciphertext_format=
                "tfhe-rs"``. Structural violations (wrong estimator class or ``n_bits``) are
                still refused. The circuit this produces has no supported execution path here.

        Returns:
            The compiled circuit (also stored as ``fhe_circuit_``).
        """
        check_is_fitted(self, attributes=["n_features_client_"])
        self._validate_boundary()

        shape = normalise_ciphertext_format(ciphertext_format)
        tfhers_status = None
        if shape == "tfhe-rs":
            tfhers_status = require_tfhe_rs_support(
                self.fhe_estimator, allow_unmeasured=allow_unmeasured_tfhe_rs
            )

        Xt = self.calibration_inputset(X_calibration)
        self._validate_calibration_inputset(Xt)
        calibration_fingerprint = inputset_fingerprint(Xt)

        kwargs: dict[str, Any] = {
            "p_error": p_error,
            "global_p_error": global_p_error,
            "show_mlir": show_mlir,
            "verbose": verbose,
            "device": device,
        }
        if rounding_threshold_bits is not None:
            self._require_rounding_support(rounding_threshold_bits)
            kwargs["rounding_threshold_bits"] = rounding_threshold_bits
        if configuration is not None:
            kwargs["configuration"] = configuration
        if shape != "concrete":
            kwargs["ciphertext_format"] = shape
        if artifacts is not None:
            kwargs["artifacts"] = artifacts
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        circuit = self.fhe_estimator.compile(Xt, **kwargs)
        self.fhe_circuit_ = circuit
        self.calibration_n_rows_ = int(Xt.shape[0])
        self.calibration_fingerprint_ = calibration_fingerprint
        self.calibration_profile_ = build_calibration_profile(
            X_calibration, Xt, fingerprint=calibration_fingerprint
        )
        # The *requested* format is a plain string; the estimator's own attribute is the
        # authority for what the circuit ended up as, so both are recorded.
        self.ciphertext_format_ = shape
        self.tfhers_status_ = tfhers_status
        json_safe = (int, float, str, bool, dict, list, type(None))
        self.compile_params_ = {
            k: v if isinstance(v, json_safe) else type(v).__name__ for k, v in kwargs.items()
        }
        self.compile_params_["ciphertext_format"] = shape
        return circuit

    def supports_rounding_threshold_bits(self) -> bool:
        """Whether the terminal estimator's ``compile()`` accepts rounding control.

        ``concrete.ml.sklearn`` estimators do **not** (verified: their ``compile``
        signature has no such parameter); the torch/Brevitas/ONNX helpers do. Ask this
        before spending a compile attempt on a knob that cannot reach the circuit.
        """
        import inspect

        try:
            parameters = inspect.signature(self.fhe_estimator.compile).parameters
        except (TypeError, ValueError):  # pragma: no cover - exotic callables
            return False
        return "rounding_threshold_bits" in parameters

    def _require_rounding_support(self, rounding_threshold_bits: Any) -> None:
        if self.supports_rounding_threshold_bits():
            return
        raise ValueError(
            "rounding_threshold_bits is not supported by this terminal estimator "
            f"({type(self.fhe_estimator).__name__}). On concrete-ml 1.9 the sklearn "
            "estimators' compile() accepts configuration, ciphertext_format, artifacts, "
            "show_mlir, p_error, global_p_error, verbose and device only — the knob "
            "exists on concrete.ml.torch.compile helpers (torch/Brevitas/ONNX adapters, "
            "Phase 1.3). For an sklearn estimator, express accumulator rounding through "
            "a concrete.fhe.Configuration instead."
        )

    def _validate_calibration_inputset(self, Xt: np.ndarray) -> None:
        if Xt.ndim != 2:
            raise ValueError(f"calibration inputset must be 2-D, got shape {Xt.shape}")
        if Xt.shape[1] != getattr(self, "n_features_transformed_", Xt.shape[1]):
            raise ValueError(
                f"calibration inputset has {Xt.shape[1]} transformed features, but the fitted "
                f"pipeline produces {self.n_features_transformed_}."
            )
        if not np.all(np.isfinite(Xt)):
            raise ValueError(
                "calibration inputset contains NaN/inf after preprocessing. Fix the client-side "
                "chain (impute before transforming) — a non-finite inputset cannot be quantised."
            )
        if Xt.shape[0] < _MIN_CALIBRATION_ROWS_WARN:
            warnings.warn(
                f"compiling on only {Xt.shape[0]} calibration rows. Concrete derives the circuit's "
                "input bounds and cryptographic parameters from this inputset; too few rows often "
                "means too-narrow bounds and silent overflow at inference time.",
                RuntimeWarning,
                stacklevel=3,
            )
        # Features constant in the calibration set get a degenerate quantisation grid.
        constant = np.flatnonzero(np.ptp(Xt, axis=0) == 0)
        if constant.size:
            warnings.warn(
                f"features at transformed indices {constant.tolist()} are constant across the "
                "calibration inputset; their quantisation grid collapses to a single value, so "
                "any variation at inference time will overflow. Calibrate on data that spans the "
                "real feature range.",
                RuntimeWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------ telemetry
    def fhe_summary(self) -> dict[str, Any]:
        """JSON-safe telemetry about this pipeline's FHE state.

        Consumed by Phase 2 (audit export) and Phase 4 (manifest provenance); every
        value is derived from the object's own state, never from configuration
        assumptions.
        """
        from importlib.metadata import PackageNotFoundError, version

        def _v(pkg: str) -> str | None:
            try:
                return version(pkg)
            except PackageNotFoundError:  # pragma: no cover - environment dependent
                return None

        estimator = self.fhe_estimator
        circuit = getattr(estimator, "fhe_circuit", None)
        info = get_catalog().get(type(estimator).__name__)
        bit_params = info.bit_width_params if info is not None else ("n_bits",)
        summary: dict[str, Any] = {
            "engine": "concrete-ml",
            "concrete_ml_version": _v("concrete-ml"),
            "concrete_python_version": _v("concrete-python"),
            "estimator": type(estimator).__name__,
            "estimator_role": self.fhe_estimator_name,
            "preprocessor_steps": [name for name, _ in self.steps[:-1]],
            # QNNs keep bit-width on the module and reject `n_bits`, so report the
            # knobs the estimator actually has rather than assuming one name.
            "bit_width_params": {name: getattr(estimator, name, None) for name in bit_params},
            "n_bits": getattr(estimator, "n_bits", None),
            "is_compiled": self.is_compiled,
            "n_features_transformed": getattr(self, "n_features_transformed_", None),
            # Requested at compile time; the concrete-ml attribute is the authority once a
            # circuit exists, so prefer it when both are present.
            "ciphertext_format": normalise_ciphertext_format(
                getattr(estimator, "ciphertext_format", None)
                or getattr(self, "ciphertext_format_", None)
            ),
        }
        if self.is_compiled and circuit is not None:
            summary.update(
                {
                    "max_integer_bit_width": int(circuit.graph.maximum_integer_bit_width()),
                    "p_error": float(circuit.p_error),
                    "calibration_n_rows": getattr(self, "calibration_n_rows_", None),
                    "calibration_fingerprint": getattr(self, "calibration_fingerprint_", None),
                    "compile_params": getattr(self, "compile_params_", {}),
                }
            )
        return summary

    def excluded_families(self) -> dict[str, str]:
        """Why some estimator families can never be the terminal step."""
        return dict(EXCLUDED_FAMILIES)

    def __repr__(self) -> str:
        if not self.steps:
            return "SplitFHEPipeline(steps=[])"
        return (
            f"SplitFHEPipeline(client={[n for n, _ in self.steps[:-1]]}, "
            f"fhe={self.fhe_estimator_name}:{type(self.fhe_estimator).__name__}"
            f"{', compiled' if self.is_compiled else ''})"
        )


def _prediction_distance(left, right) -> float:
    """How far two prediction arrays are apart, for labels or for values.

    Labels (integer dtype on either side) count disagreements; continuous outputs
    use the mean absolute difference. Used only to pick the representation a stored
    sklearn model was fitted on, never reported as a metric.
    """
    left = np.asarray(left)
    right = np.asarray(right)
    if np.issubdtype(left.dtype, np.integer) or np.issubdtype(right.dtype, np.integer):
        return float(np.mean(left != right))
    return float(np.mean(np.abs(left.astype(float) - right.astype(float))))


def _fingerprint(array: np.ndarray) -> str:
    """SHA-256 of the calibration inputset, stable across platforms.

    Floats are hashed as float64 little-endian so the digest does not depend on
    the producer's byte order; shape is included so a reshaped-but-equal buffer
    cannot collide with the original.
    """
    return inputset_fingerprint(array)


def inputset_fingerprint(array: np.ndarray) -> str:
    """Public name for the calibration-inputset digest (Phase 3/4 provenance)."""
    contiguous = np.ascontiguousarray(array, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


# ------------------------------------------------------------------ calibration metadata
#: Quantile levels recorded for every feature (raw client input and transformed input).
_QUANTILE_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
_QUANTILE_LABELS = ("p05", "p25", "p50", "p75", "p95")
_PSI_BIN_COUNT = 10


def _column_calibration_sketch(values: np.ndarray) -> dict[str, Any]:
    """Per-column min/max, quantile sketch and PSI reference bins for a 2-D array."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        array = np.asarray(array, dtype=np.float64).reshape(len(array), -1)
    n_features = int(array.shape[1]) if array.ndim == 2 else 0
    mins: list[float | None] = []
    maxs: list[float | None] = []
    quantiles: dict[str, list[float | None]] = {label: [] for label in _QUANTILE_LABELS}
    psi_edges: list[list[float]] = []
    psi_reference: list[list[float]] = []
    for index in range(n_features):
        column = array[:, index]
        finite = column[np.isfinite(column)]
        if finite.size == 0:
            mins.append(None)
            maxs.append(None)
            for label in _QUANTILE_LABELS:
                quantiles[label].append(None)
            psi_edges.append([])
            psi_reference.append([])
            continue
        mins.append(float(finite.min()))
        maxs.append(float(finite.max()))
        quantile_values = np.quantile(finite, _QUANTILE_LEVELS)
        for label, value in zip(_QUANTILE_LABELS, quantile_values, strict=True):
            quantiles[label].append(float(value))
        # Decile edges define <10% equal-mass bins (with outer -inf/+inf bins).
        edges = np.quantile(finite, np.linspace(0.1, 0.9, _PSI_BIN_COUNT - 1))
        bins = np.searchsorted(edges, finite, side="right")
        counts = np.bincount(bins, minlength=_PSI_BIN_COUNT).astype(np.float64)
        psi_edges.append([float(edge) for edge in edges])
        psi_reference.append([float(count) for count in (counts / finite.size)])
    return {
        "min": mins,
        "max": maxs,
        "quantiles": quantiles,
        "psi_edges": psi_edges,
        "psi_reference_proportions": psi_reference,
    }


def build_calibration_profile(
    X_raw: Any, X_transformed: np.ndarray, *, fingerprint: str | None = None
) -> dict[str, Any]:
    """Build the JSON-safe client calibration profile stored inside ``.hebundle``.

    Args:
        X_raw: Raw client-side calibration inputset (before preprocessing).
        X_transformed: Transformed calibration inputset entering the circuit.
        fingerprint: Optional SHA-256 of ``X_transformed``; computed when omitted.

    Returns:
        A dictionary with ``profile_version``, ``n_rows``, the inputset fingerprint,
        quantile labels/levels and per-scope ``client``/``transformed`` blocks
        (min/max, quantile sketch, PSI decile edges and reference proportions).
    """
    transformed = np.asarray(X_transformed, dtype=np.float64)
    try:
        raw = np.asarray(X_raw, dtype=np.float64)
        if raw.ndim != 2:
            raw = None
    except (TypeError, ValueError):
        raw = None
    digest = fingerprint or inputset_fingerprint(transformed)
    return {
        "profile_version": 1,
        "n_rows": int(transformed.shape[0]),
        "inputset_fingerprint": digest,
        "quantile_levels": [float(level) for level in _QUANTILE_LEVELS],
        "quantile_labels": list(_QUANTILE_LABELS),
        "psi_bin_count": _PSI_BIN_COUNT,
        "client": None if raw is None else _column_calibration_sketch(raw),
        "transformed": _column_calibration_sketch(transformed),
    }
