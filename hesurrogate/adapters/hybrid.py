"""Hybrid pipelines: a client-side torch model with designated FHE submodules.

A :class:`HybridSplitPipeline` is **not** a ``SplitFHEPipeline``. The split pipeline's
contract is one terminal estimator that owns the whole circuit; a hybrid model keeps most
of its weights on the client and moves only named submodules (`named_modules()` keys) to
the server, each compiled into its own per-shape circuit. Everywhere else in HESurrogate
assumes the single-terminal-step structure, so this class is deliberately separate and
reports ``structure="hybrid"`` in its summaries.

Boundary (the invariant this class adds): the **client** holds the model and its remaining
weights; the **server** holds only the designated segments' weights and circuits. The
private key and the plaintext features never leave the client.

torch, concrete and brevitas are imported inside methods: ``import
hesurrogate.adapters.hybrid`` must not pull the backend.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

__all__ = ["HybridPipelineError", "HybridSplitPipeline"]


class HybridPipelineError(RuntimeError):
    """A hybrid pipeline was used before compiling, or with a structure it cannot accept."""


def _as_matrix(X: Any) -> np.ndarray:
    """Features as a finite 2-D float64 matrix (frames are accepted, categories are not)."""
    try:
        matrix = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise HybridPipelineError(f"features must be numeric: {error}") from error
    if matrix.ndim != 2:
        raise HybridPipelineError(f"features must be 2-D, got shape {matrix.shape}")
    if matrix.shape[0] < 1:
        raise HybridPipelineError("a hybrid request needs at least one row")
    if not np.all(np.isfinite(matrix)):
        raise HybridPipelineError("features contain NaN/inf; impute before inference")
    return matrix


class HybridSplitPipeline:
    """Wrap ``HybridFHEModel`` with the small predict/compile surface HESurrogate uses.

    Args:
        model: A fitted ``torch.nn.Module`` in eval mode.
        module_names: Names of the submodules to execute in FHE, as they appear in
            ``model.named_modules()``. Selection is explicit (no automatic picker).
        task: ``"classifier"`` (argmax over logits) or ``"regressor"`` (values).
        model_name: Concrete's model name; it becomes the directory name inside a saved
            hybrid bundle and must be reused by the server side.
        server_remote_address: Address the client posts ciphertexts to. Only needed for
            ``fhe="execute"``; simulation runs the local circuit.
        verbose: Passed to ``HybridFHEModel``.
    """

    structure = "hybrid"

    def __init__(
        self,
        model: Any,
        module_names: str | Iterable[str],
        *,
        task: str = "classifier",
        model_name: str = "model",
        server_remote_address: str | None = None,
        verbose: int = 0,
    ) -> None:
        if task not in ("classifier", "regressor"):
            raise HybridPipelineError(f"task must be 'classifier' or 'regressor', got {task!r}")
        names = [module_names] if isinstance(module_names, str) else list(module_names)
        if not names:
            raise HybridPipelineError("at least one module name is required")
        available = {name for name, _ in model.named_modules() if name}
        unknown = [name for name in names if name not in available]
        if unknown:
            raise HybridPipelineError(
                f"unknown module names {unknown}; available named_modules: {sorted(available)}"
            )
        self.model = model
        self.module_names = names
        self.task = task
        self.model_name = model_name
        self.server_remote_address = server_remote_address
        self.verbose = int(verbose)
        self._hybrid: Any = None
        self.compile_params_: dict[str, Any] = {}

    # ------------------------------------------------------------------ backend
    def _require_torch(self):
        try:
            import torch
        except ModuleNotFoundError as error:  # pragma: no cover - core dependency
            raise ImportError("hybrid pipelines need torch (a concrete-ml dependency)") from error
        return torch

    @property
    def hybrid(self):
        """The underlying ``HybridFHEModel`` (built on first use)."""
        if self._hybrid is None:
            from concrete.ml.torch.hybrid_model import HybridFHEModel

            model = self.model
            if hasattr(model, "eval"):
                model.eval()
            self._hybrid = HybridFHEModel(
                model,
                self.module_names,
                server_remote_address=self.server_remote_address,
                model_name=self.model_name,
                verbose=self.verbose,
            )
        return self._hybrid

    @property
    def is_compiled(self) -> bool:
        """Whether every remote module carries a compiled circuit."""
        if self._hybrid is None:
            return False
        modules = getattr(self._hybrid, "remote_modules", {}) or {}
        if not modules:
            return False
        return all(
            getattr(remote, "private_q_module", None) is not None
            for remote in modules.values()
        )

    def _tensor(self, matrix: np.ndarray):
        torch = self._require_torch()
        return torch.tensor(matrix, dtype=torch.float32)

    # ---------------------------------------------------------------- compile
    def compile(
        self,
        X: Any,
        *,
        n_bits: int | dict[str, int] | None = None,
        p_error: float | None = None,
        rounding_threshold_bits: int | None = None,
        configuration: Any = None,
        device: str = "cpu",
    ) -> Any:
        """Compile every remote module on a **one-row** calibration sample.

        Concrete traces the model once to learn each module's input shape, so the batch
        dimension of the calibration sample must be 1 (the same constraint as the standard
        split pipeline: remote calls are per row).

        Args:
            X: Raw client-side features; the first row is the calibration sample.
            n_bits: Quantisation width (int or per-module dict); ``None`` keeps the
                constructor/serialized default.
            p_error: PBS error probability.
            rounding_threshold_bits: Accumulator rounding, where supported.
            configuration: A ``concrete.fhe.Configuration``.
            device: ``"cpu"`` or ``"cuda"``.

        Returns:
            The underlying ``HybridFHEModel``.
        """
        matrix = _as_matrix(X)
        sample = self._tensor(matrix[:1])
        params: dict[str, Any] = {"device": device}
        if n_bits is not None:
            params["n_bits"] = n_bits
        if p_error is not None:
            params["p_error"] = p_error
        if rounding_threshold_bits is not None:
            params["rounding_threshold_bits"] = rounding_threshold_bits
        if configuration is not None:
            params["configuration"] = configuration
        self.hybrid.compile_model(sample, **params)
        self.compile_params_ = {
            key: value
            if isinstance(value, (int, float, str, bool, dict, type(None)))
            else repr(value)
            for key, value in params.items()
        }
        return self.hybrid

    def _require_compiled(self, action: str) -> None:
        if not self.is_compiled:
            raise HybridPipelineError(
                f"{action} needs compiled remote modules; call compile(X_calibration) first"
            )

    # --------------------------------------------------------------- predict
    def _forward(self, X: Any, mode: str) -> np.ndarray:
        torch = self._require_torch()
        matrix = _as_matrix(X)
        with torch.no_grad():
            output = self.hybrid.forward(self._tensor(matrix), fhe=mode)
        values = np.asarray(output.detach().cpu().numpy(), dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        return values

    def predict_float(self, X: Any) -> np.ndarray:
        """Client-side float forward pass (``fhe="disable"``)."""
        values = self._forward(X, "disable")
        return self._decode(values)

    def predict_simulate(self, X: Any) -> np.ndarray:
        """FHE simulation of every remote module (local circuit replay, not encryption)."""
        self._require_compiled("predict_simulate")
        values = self._forward(X, "simulate")
        return self._decode(values)

    def predict_fhe(self, X: Any) -> np.ndarray:
        """Encrypted execution through a server address.

        Raises:
            HybridPipelineError: Without a ``server_remote_address`` and an initialised
                client (the Phase 6 runtime does not serve hybrid segments yet).
        """
        if not self.server_remote_address:
            raise HybridPipelineError(
                "fhe='execute' needs server_remote_address pointing at a hybrid runtime; "
                "that runtime is P6.2b.2. Use predict_simulate for development."
            )
        self._require_compiled("predict_fhe")
        return self._decode(self._forward(X, "execute"))

    def predict_proba(self, X: Any, *, mode: str = "simulate") -> np.ndarray:
        """Class probabilities (classifiers only), softmax over the model's logits."""
        if self.task != "classifier":
            raise HybridPipelineError("predict_proba needs a classifier hybrid pipeline")
        if mode not in ("disable", "clear", "simulate", "execute"):
            raise HybridPipelineError(f"unknown mode {mode!r}")
        fhe = "disable" if mode in ("disable", "clear") else mode
        if fhe == "simulate":
            self._require_compiled("predict_proba(mode='simulate')")
        logits = self._forward(X, fhe)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)

    def _decode(self, values: np.ndarray) -> np.ndarray:
        if self.task == "classifier":
            return np.argmax(values, axis=1)
        return values[:, 0]

    def __call__(self, X: Any) -> np.ndarray:
        return self.predict_simulate(X)

    # --------------------------------------------------------------- telemetry
    def circuit_profiles(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Per-module, per-input-shape circuit counters (from the compiled circuits)."""
        profiles: dict[str, dict[str, dict[str, Any]]] = {}
        if self._hybrid is None:
            return profiles
        for name, remote in (getattr(self._hybrid, "remote_modules", {}) or {}).items():
            quantized = getattr(remote, "private_q_module", None)
            if quantized is None:
                continue
            modules = quantized if isinstance(quantized, dict) else {"default": quantized}
            shapes: dict[str, dict[str, Any]] = {}
            for shape_key, module in modules.items():
                circuit = getattr(module, "fhe_circuit", None)
                if circuit is None:
                    continue
                quantizers = list(getattr(module, "input_quantizers", []) or [])
                shapes[str(shape_key)] = {
                    "n_bits": getattr(quantizers[0], "n_bits", None) if quantizers else None,
                    "max_integer_bit_width": int(circuit.graph.maximum_integer_bit_width()),
                    "programmable_bootstrap_count": int(circuit.programmable_bootstrap_count),
                    "key_switch_count": int(circuit.key_switch_count),
                    "complexity": float(circuit.complexity),
                }
            profiles[name] = {"shapes": shapes}
        return profiles

    def fhe_summary(self) -> dict[str, Any]:
        """JSON-safe telemetry; ``structure`` says this is not a split pipeline."""
        modules = self.modules_report()
        return {
            "structure": "hybrid",
            "engine": "concrete-ml",
            "model_name": self.model_name,
            "modules": modules,
            "module_shape_counts": {
                entry["module"]: len(entry["shapes"]) for entry in modules
            },
            "is_compiled": self.is_compiled,
            "compile_params": dict(self.compile_params_),
            "task": self.task,
            "claim": (
                "hybrid: designated modules execute in FHE; the rest runs client-side in "
                "plaintext. Numbers from this object are fhe='simulate' unless stated."
            ),
        }

    def modules_report(self) -> list[dict[str, Any]]:
        """Module names, their shape circuits and counters, in selection order."""
        profiles = self.circuit_profiles()
        report: list[dict[str, Any]] = []
        for name in self.module_names:
            entry = profiles.get(name) or {"shapes": {}}
            report.append(
                {
                    "module": name,
                    "shapes": entry.get("shapes") or {},
                }
            )
        return report

    def save_and_clear_private_info(self, path: Any, *, via_mlir: bool = True) -> Any:
        """Delegate concrete's hybrid export (the bundle layer wraps this)."""
        self._require_compiled("save_and_clear_private_info")
        return self.hybrid.save_and_clear_private_info(path, via_mlir=via_mlir)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"HybridSplitPipeline(model={self.model_name!r}, modules={self.module_names}, "
            f"compiled={self.is_compiled})"
        )
