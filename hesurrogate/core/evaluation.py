"""`FHEScoringPipeline` — FHE evaluation as an sklearn estimator (plan §2 Phase 2.2–2.3).

Why a wrapper and not a scorer
------------------------------
``SurrogateRandomCV.fit`` hands each candidate fold to
``sklearn.model_selection._validation._fit_and_score`` with ``self.scorer_``. The only
honest place to compile a circuit is therefore the estimator's ``fit``: it is the one
call that receives the fold's **training** rows, which are the only rows allowed to
shape the circuit's input bounds and cryptographic parameters. Compiling inside the
scorer would calibrate on validation data — the classic silent leak.

What a fold does
----------------
1. fit the client preprocessor + terminal estimator in plaintext;
2. ``compile(X_train)`` — calibration is the fold's **training** split, and its
   SHA-256 fingerprint is recorded;
3. ``predict`` returns **simulated** predictions (quantised + PBS noise);
4. every outcome — bits, ``p_error``, compile seconds, failure — lands in
   :attr:`fhe_telemetry_`, which the Phase 2.3/2.4 scorer reads.

Failure policy (P2.3)
---------------------
A candidate whose circuit cannot be compiled **does not raise**: the search would lose
the fold and the failure would appear as a mysterious ``nan``. Instead the wrapper
falls back to plaintext predictions, sets :attr:`fhe_failure_`, and lets the scorer
apply a floor penalty. A fallback that silently scored like a clean candidate would be
worse than an exception, so :attr:`fhe_mode_` records what actually produced the
predictions and the scorer treats a failure as a rejection.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.base import clone as sklearn_clone

from hesurrogate.adapters.catalog import get_catalog
from hesurrogate.core.search_space import compile_kwargs, n_bits_for

__all__ = ["FHEScoringPipeline", "FHEPenalty"]

#: Score returned for a candidate whose circuit failed, expressed as a fraction of the
#: observed score range. Deliberately *below* any real score so a failed candidate can
#: never win a comparison, while keeping the surrogate surface finite.
FHEPenalty = -1.0e6


class FHEScoringPipeline(BaseEstimator):
    """Wrap a :class:`SplitFHEPipeline` so cross-validation scores the FHE model.

    Args:
        pipeline: The split pipeline (client preprocessor + terminal estimator). It is
            cloned per fit, so the search may hand the same object to every fold.
        simulate: ``True`` (default) scores with ``fhe="simulate"`` after compiling.
            ``False`` keeps the plaintext baseline — used to measure the
            clear-vs-simulate delta, never as a substitute for the FHE score.
        fhe_n_bits: Bit-width to push into the terminal estimator (only when the
            catalogue says that estimator takes ``n_bits``; QNN adapters keep their
            own ``module__n_bits`` knobs).
        fhe_rounding_bits, fhe_error_mode, fhe_error_rate: Sampled compile knobs;
            translated by :func:`hesurrogate.core.search_space.compile_kwargs`.
        compile_at_fit: Set ``False`` to skip compilation entirely (structure-only
            tests). Predictions then fall back to plaintext and telemetry says so.

    Attributes:
        All four are set by ``fit``; reading them before that raises or returns ``None``.

        pipeline_: The fitted clone.
        fhe_telemetry_: JSON-safe dict — estimator, mode actually used, bit-widths,
            ``p_error``, compile seconds, calibration rows/fingerprint, failure text.
        fhe_failure_: ``None`` when the circuit compiled, else the exception summary.
        fhe_mode_: ``"simulate"``, ``"clear"`` (simulate disabled) or
            ``"clear_fallback"`` (simulate requested, compilation failed).
    """

    def __init__(
        self,
        pipeline: Any = None,
        *,
        simulate: bool = True,
        fhe_n_bits: int | None = None,
        fhe_rounding_bits: int | None = None,
        fhe_error_mode: str | None = None,
        fhe_error_rate: float | None = None,
        compile_at_fit: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.simulate = simulate
        self.fhe_n_bits = fhe_n_bits
        self.fhe_rounding_bits = fhe_rounding_bits
        self.fhe_error_mode = fhe_error_mode
        self.fhe_error_rate = fhe_error_rate
        self.compile_at_fit = compile_at_fit

    # ------------------------------------------------------------------ sklearn API
    # NOTE (scikit-learn 1.5, our pin): `is_classifier` reads `_estimator_type`
    # directly; `sklearn.utils.get_tags` / `__sklearn_tags__` only arrive in 1.6.
    # So the estimator type is delegated through the `_estimator_type` property below
    # rather than a tags override — overriding the 1.6 API here would be dead code
    # that silently stops working the day the pin moves.
    @property
    def _estimator_type(self) -> str | None:
        """Classifier/regressor identity, taken from the wrapped pipeline."""
        inner = self._inner()
        return None if inner is None else getattr(inner, "_estimator_type", None)

    def _more_tags(self) -> dict[str, bool]:
        """Supervised-only: the wrapper has no unsupervised path."""
        return {"requires_y": True}

    @property
    def classes_(self):
        """Class labels of the fitted inner pipeline (classifiers only)."""
        return self._fitted().classes_

    def _inner(self):
        """The pipeline to introspect: the fitted clone when present, else the spec."""
        return getattr(self, "pipeline_", None) or self.pipeline

    def _fitted(self):
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("FHEScoringPipeline is not fitted; call fit(X, y) first.")
        return self.pipeline_

    # ------------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        """Fit the plaintext model, then compile its circuit on this fold's X."""
        if self.pipeline is None:
            raise ValueError("FHEScoringPipeline needs a `pipeline` (a SplitFHEPipeline).")

        self.pipeline_ = sklearn_clone(self.pipeline)
        self._inject_bit_width()
        self.pipeline_.fit(X, y)

        self.fhe_failure_ = None
        self.compile_seconds_ = None
        self.fhe_mode_ = "clear"
        telemetry: dict[str, Any] = {
            "estimator": type(self.pipeline_.fhe_estimator).__name__,
            "simulate_requested": bool(self.simulate),
            "compile_at_fit": bool(self.compile_at_fit),
            "n_train_rows": int(np.shape(X)[0]),
        }

        if self.simulate and self.compile_at_fit:
            telemetry.update(self._compile_on_fold(X))
        else:
            telemetry["is_compiled"] = False

        self.fhe_telemetry_ = telemetry
        return self

    def _inject_bit_width(self) -> None:
        """Push the sampled ``n_bits`` into the terminal estimator, when it takes one."""
        bits = n_bits_for(self.get_params())
        if bits is None:
            return
        estimator = self.pipeline_.fhe_estimator
        info = get_catalog().get(type(estimator).__name__)
        # QNN adapters keep bit-width on the module; the catalogue records that.
        if info is None or info.bit_width_params != ("n_bits",):
            return
        self.pipeline_.set_params(**{f"{self.pipeline_.fhe_estimator_name}__n_bits": bits})

    def _compile_on_fold(self, X) -> dict[str, Any]:
        """Compile with the fold's training data, converting failure into telemetry."""
        try:
            kwargs = compile_kwargs(self.get_params())
        except ValueError as exc:  # inconsistent knobs: a search-space bug, not a candidate
            self.fhe_failure_ = f"invalid FHE parameters: {exc}"
            self.fhe_mode_ = "clear_fallback"
            return {"is_compiled": False, "compile_error": self.fhe_failure_}

        started = perf_counter()
        try:
            self.pipeline_.compile(X, **kwargs)
        except Exception as exc:  # noqa: BLE001 - every compile failure is a trial outcome
            self.compile_seconds_ = perf_counter() - started
            self.fhe_failure_ = f"{type(exc).__name__}: {exc}"
            self.fhe_mode_ = "clear_fallback"
            return {
                "is_compiled": False,
                "compile_error": self.fhe_failure_,
                "compile_seconds": round(self.compile_seconds_, 4),
            }

        self.compile_seconds_ = perf_counter() - started
        self.fhe_mode_ = "simulate"
        summary = self.pipeline_.fhe_summary()
        return {
            "is_compiled": True,
            "compile_seconds": round(self.compile_seconds_, 4),
            "compile_kwargs": summary.get("compile_params", {}),
            "max_integer_bit_width": summary.get("max_integer_bit_width"),
            "p_error": summary.get("p_error"),
            "calibration_n_rows": summary.get("calibration_n_rows"),
            "calibration_fingerprint": summary.get("calibration_fingerprint"),
            "bit_width_params": summary.get("bit_width_params"),
        }

    # ------------------------------------------------------------------- predict
    def predict(self, X):
        """Predict with the mode telemetry says was used: simulate, else plaintext."""
        pipeline = self._fitted()
        if self.simulate and pipeline.is_compiled:
            return pipeline.predict_simulate(X)
        return pipeline.predict_clear(X)

    def predict_proba(self, X):
        """Class probabilities in the mode telemetry reports: simulate, else plaintext."""
        pipeline = self._fitted()
        if not hasattr(pipeline.fhe_estimator, "predict_proba"):
            raise AttributeError(f"{type(pipeline.fhe_estimator).__name__} has no predict_proba")
        if self.simulate and pipeline.is_compiled:
            return pipeline.predict_proba_with(X, fhe="simulate")
        return pipeline.predict_proba_with(X, fhe="clear")

    def score(self, X, y=None):
        """Default metric, computed from this wrapper's own predictions.

        BaseEstimator provides no ``score`` (only the mixins do), and inheriting the
        pipeline's would score the *plaintext* path. Scoring ``self.predict`` keeps the
        number consistent with the mode telemetry reports: a simulated candidate is
        scored on simulated predictions. Accuracy for classifiers, R² for regressors —
        the same defaults sklearn's mixins use, so ``scoring=None`` means the same thing
        it would for the underlying estimator.
        """
        from sklearn.base import is_classifier
        from sklearn.metrics import accuracy_score, r2_score

        predictions = self.predict(X)
        if is_classifier(self._inner()):
            return float(accuracy_score(y, predictions))
        return float(r2_score(y, predictions))

    # ------------------------------------------------------------------ telemetry
    @property
    def fhe_failed(self) -> bool:
        """True when simulation was requested and the circuit could not compile."""
        return getattr(self, "fhe_failure_", None) is not None

    def clear_vs_simulate_delta(self, X, y) -> dict[str, float] | None:
        """Agreement and error shift between plaintext and simulated predictions.

        Returns ``None`` when there is nothing to compare (clear mode, no circuit, or an
        unfitted wrapper). Classification reports accuracy of each path plus the
        disagreement rate; regression reports the mean absolute shift.
        """
        if not hasattr(self, "pipeline_"):
            return None
        pipeline = self._fitted()
        if not (self.simulate and pipeline.is_compiled):
            return None
        clear = np.asarray(pipeline.predict_clear(X))
        sim = np.asarray(pipeline.predict_simulate(X))
        identical = clear.shape == sim.shape
        out = {
            "n_rows": float(np.shape(X)[0]),
            "prediction_agreement": float(np.mean(clear == sim)) if identical else float("nan"),
            "mean_abs_shift": float(np.mean(np.abs(clear.astype(float) - sim.astype(float))))
            if identical
            else float("nan"),
        }
        y = np.asarray(y)
        if y.ndim == 1 and clear.shape == y.shape:
            out["accuracy_clear"] = float(np.mean(clear == y))
            out["accuracy_simulate"] = float(np.mean(sim == y))
            out["accuracy_shift"] = out["accuracy_simulate"] - out["accuracy_clear"]
        return out

    def get_fhe_telemetry(self) -> dict[str, Any]:
        """Telemetry plus the mode actually used — what the audit export stores."""
        telemetry = dict(getattr(self, "fhe_telemetry_", {}) or {})
        telemetry["fhe_mode"] = getattr(self, "fhe_mode_", None)
        telemetry["failed"] = self.fhe_failed
        return telemetry

    def __repr__(self) -> str:
        mode = getattr(self, "fhe_mode_", "unfitted")
        base = getattr(self.pipeline, "fhe_estimator", None)
        name = type(base).__name__ if base is not None else "?"
        return f"FHEScoringPipeline({name}, mode={mode}, simulate={self.simulate})"
