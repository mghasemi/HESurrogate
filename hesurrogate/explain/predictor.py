"""The single funnel between Phase 5 diagnostics and simulated FHE predictions.

Every diagnostic in :mod:`hesurrogate.explain` accepts either a fitted
:class:`~hesurrogate.core.split.SplitFHEPipeline` or a :class:`SimulationPredictor`
and asks *this* object for predictions. That is deliberate: an explanation is only
faithful when it describes the decision boundary the circuit actually computes, so no
diagnostic may reach for ``predict_clear`` on its own.

The three modes are the same three claims the rest of the library makes:

* ``"simulate"`` (default) — quantised circuit replayed by the Virtual Library.
  Requires a compiled pipeline. **This is not encryption.**
* ``"clear"`` — the unquantised plaintext estimator. Used as the *reference* in the
  fidelity report; never the basis of a claim about the circuit.
* ``"execute"`` — encrypted TFHE execution. Requires keygen, so it is opt-in.

Boundary: the client preprocessor runs in plaintext in all three modes — the
predictor transforms raw (client-side) features and only the terminal estimator is
quantised or encrypted.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from hesurrogate.core.split import SplitFHEPipeline

__all__ = ["CLAIMS", "SimulationPredictor", "as_predictor"]

Mode = Literal["float", "clear", "simulate", "execute"]
Task = Literal["classifier", "regressor"]

_MODES = ("float", "clear", "simulate", "execute")
_TASKS = ("classifier", "regressor")

#: What each mode actually establishes. Reports quote these strings verbatim.
CLAIMS: dict[str, str] = {
    "float": (
        "unquantised float model on plaintext features — the reference the quantised "
        "circuit is compared against, not what the server computes"
    ),
    "clear": (
        "quantised graph executed with FHE disabled (Concrete's fhe=\"disable\"): "
        "quantisation applied, nothing encrypted"
    ),
    "simulate": (
        "quantised circuit replayed by the concrete Virtual Library; quantisation loss and "
        "PBS noise are visible, but nothing was encrypted"
    ),
    "execute": "encrypted TFHE execution on real ciphertexts (keys were generated)",
}

#: Estimator names without a scikit-learn mixin (or ``_estimator_type``) to learn from.
_REGRESSOR_NAMES = frozenset(
    {"Ridge", "Lasso", "ElasticNet", "LinearRegression", "LinearSVR", "SGDRegressor"}
)


class SimulationPredictor:
    """Bind a fitted split pipeline to exactly one prediction mode.

    Args:
        pipeline: A fitted :class:`SplitFHEPipeline`. For ``mode="simulate"`` it must
            also be compiled, because concrete-ml 1.9 replays the compiled circuit.
        mode: ``"simulate"`` (default), ``"clear"`` (quantised, FHE disabled),
            ``"float"`` (unquantised reference) or ``"execute"``.
        task: ``"classifier"``/``"regressor"`` override. By default the task is read
            from the terminal estimator's ``_estimator_type``/``_resolved_task_`` and
            only then from the class name — a documented heuristic, because generic
            adapters resolve their role from the fitted target dtype.

    Attributes:
        mode: The mode this predictor answers in.
        pipeline: The wrapped pipeline (client side plaintext, server side FHE).
    """

    def __init__(
        self,
        pipeline: SplitFHEPipeline,
        *,
        mode: Mode = "simulate",
        task: Task | None = None,
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}; got {mode!r}")
        if task is not None and task not in _TASKS:
            raise ValueError(f"task must be None or one of {_TASKS}; got {task!r}")
        if not hasattr(pipeline, "predict_simulate") or not hasattr(pipeline, "fhe_estimator"):
            raise TypeError(
                "SimulationPredictor wraps a SplitFHEPipeline (or anything exposing "
                f"predict_simulate and fhe_estimator); got {type(pipeline).__name__}."
            )
        self.pipeline = pipeline
        self.mode = mode
        self._task = task

    # ------------------------------------------------------------------ metadata
    @property
    def task(self) -> str:
        """``"classifier"`` or ``"regressor"`` for this terminal estimator."""
        if self._task is not None:
            return self._task
        estimator = self.pipeline.fhe_estimator
        declared = getattr(estimator, "_estimator_type", None)
        if declared in _TASKS:
            return declared
        resolved = getattr(estimator, "_resolved_task_", None)
        if resolved in _TASKS:
            return resolved
        name = type(estimator).__name__
        if "Classifier" in name or name == "LinearSVC":
            return "classifier"
        if "Regressor" in name or name in _REGRESSOR_NAMES:
            return "regressor"
        # Documented heuristic: a predict_proba is the only capability signal left.
        return "classifier" if hasattr(estimator, "predict_proba") else "regressor"

    @property
    def claim(self) -> str:
        """One sentence stating what numbers from this predictor are."""
        return CLAIMS[self.mode]

    @property
    def is_compiled(self) -> bool:
        """Whether the wrapped pipeline carries a compiled circuit."""
        return bool(getattr(self.pipeline, "is_compiled", False))

    @property
    def classes_(self) -> np.ndarray | None:
        """Class labels for a classifier, ``None`` for a regressor."""
        return getattr(self.pipeline.fhe_estimator, "classes_", None)

    @property
    def feature_names_in_(self) -> list[str] | None:
        """Client-side column names when the pipeline was fitted on a frame."""
        names = getattr(self.pipeline, "client_feature_names_", None)
        return [str(name) for name in names] if names is not None else None

    @property
    def n_features_in_(self) -> int | None:
        """Client-side feature count (before the plaintext preprocessor)."""
        return getattr(self.pipeline, "n_features_client_", None)

    # ---------------------------------------------------------------- prediction
    def predict(self, X: Any) -> np.ndarray:
        """Predict in this predictor's mode on raw, client-side features."""
        if self.mode == "float":
            return np.asarray(self.pipeline.predict_float(X))
        if self.mode == "clear":
            return np.asarray(self.pipeline.predict_clear(X))
        if self.mode == "simulate":
            return np.asarray(self.pipeline.predict_simulate(X))
        return np.asarray(self.pipeline.predict_fhe(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities in this predictor's mode (classifiers only)."""
        if self.task != "classifier":
            raise AttributeError(
                f"{type(self.pipeline.fhe_estimator).__name__} is a regressor: it has no "
                "class probabilities, so probability-based diagnostics do not apply."
            )
        if self.mode == "float":
            return np.asarray(self.pipeline.predict_proba_float(X))
        return np.asarray(self.pipeline.predict_proba_with(X, fhe=self.mode))

    def __call__(self, X: Any) -> np.ndarray:
        return self.predict(X)

    def response(self, X: Any, *, proba_class: int | None = 1) -> np.ndarray:
        """The scalar output the diagnostics explain.

        For a classifier this is the probability of one class (positional index into
        ``predict_proba``, default the second column — the positive class of a binary
        problem); for a regressor it is the prediction. ``proba_class=None`` forces the
        predicted label/value, which is what permutation importance scores.

        Args:
            X: Raw client-side features.
            proba_class: Positional class column for classifiers, ``None`` for labels.

        Returns:
            A one-dimensional ``float64`` array.
        """
        if self.task == "classifier" and proba_class is not None:
            proba = self.predict_proba(X)
            if proba.ndim != 2 or not -proba.shape[1] < proba_class < proba.shape[1]:
                raise ValueError(
                    f"proba_class={proba_class!r} is out of range for a classifier with "
                    f"{proba.shape[1]} classes; pass a positional column or None."
                )
            return proba[:, proba_class]
        return self.predict(X).astype(float)

    def fhe_summary(self) -> dict[str, Any]:
        """Pipeline telemetry plus the mode/claim this predictor is bound to."""
        summary = dict(self.pipeline.fhe_summary())
        summary["mode"] = self.mode
        summary["claim"] = self.claim
        return summary

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SimulationPredictor({self.pipeline!r}, mode={self.mode!r}, task={self.task!r})"


def as_predictor(model: Any, *, task: Task | None = None) -> SimulationPredictor:
    """Coerce a pipeline, bundle or predictor into a ``SimulationPredictor``.

    Args:
        model: A :class:`SimulationPredictor` (returned unchanged), a fitted
            ``SplitFHEPipeline``, or a bundle exposing ``.pipeline``.
        task: Optional task override for the coerced predictor.

    Returns:
        A predictor in ``"simulate"`` mode — the mode every diagnostic requires.

    Raises:
        TypeError: If ``model`` is none of the above.
    """
    if isinstance(model, SimulationPredictor):
        return model
    if hasattr(model, "pipeline") and hasattr(model.pipeline, "predict_simulate"):
        return SimulationPredictor(model.pipeline, mode="simulate", task=task)
    if hasattr(model, "predict_simulate") and hasattr(model, "fhe_estimator"):
        return SimulationPredictor(model, mode="simulate", task=task)
    raise TypeError(
        "Phase 5 diagnostics need a fitted SplitFHEPipeline, a SimulationPredictor or a "
        f"bundle exposing .pipeline; got {type(model).__name__}."
    )
