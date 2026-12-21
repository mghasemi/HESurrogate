"""Run an FHE-aware search as one experiment and return its leaderboard row.

The experiment endpoint is a **development control plane**: it fits, compiles and scores
candidates synchronously on the server that hosts it. That is acceptable for a small
``max_iter`` and a bounded dataset (enforced below); a production control plane would put
the same call behind a job queue.

Boundary: the search is plaintext. Candidates are *scored* with ``fhe="simulate"`` — the
leaderboard's ``accuracy_simulated`` column is a simulated-circuit number, while
``accuracy_float`` is the unquantised model on the same rows. They are different claims
and are labelled as such.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_catalog, get_fhe_estimator
from hesurrogate.core.evaluation import FHEScoringPipeline
from hesurrogate.core.objective import circuit_profile
from hesurrogate.core.search import FHESurrogateSearch
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.explain._data import jsonable

__all__ = [
    "ExperimentSpec",
    "LIMITS",
    "run_experiment",
]

#: Hard limits for the synchronous development endpoint.
LIMITS = {
    "min_rows": 10,
    "max_rows": 2000,
    "max_features": 32,
    "n_bits": (2, 8),
    "max_iter": (1, 20),
    "min_evals": (1, 20),
    "cv": (2, 5),
    "max_bit_width": (4, 64),
    "p_error": (1e-4, 1e-1),
}


@dataclass(frozen=True)
class ExperimentSpec:
    """Validated experiment request (see :data:`LIMITS`)."""

    estimator: str = "LogisticRegression"
    n_bits_min: int = 2
    n_bits_max: int = 6
    max_bit_width: int | None = 24
    max_latency_ms: float | None = None
    p_error: float | None = None
    error_mode: str = "p_error"
    max_iter: int = 4
    min_evals: int = 2
    cv: int = 3
    simulate: bool = True
    random_state: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ExperimentSpec:
        """Validate a JSON payload into a spec.

        Raises:
            ValueError: On an unknown estimator, an out-of-range knob, or an invalid
                error mode.
        """
        estimator = str(payload.get("estimator", cls.estimator))
        if estimator not in get_catalog():
            raise ValueError(
                f"{estimator!r} is not in the FHE estimator catalogue; use one of "
                f"{sorted(get_catalog())}"
            )
        n_bits_min = int(payload.get("n_bits_min", cls.n_bits_min))
        n_bits_max = int(payload.get("n_bits_max", cls.n_bits_max))
        low, high = LIMITS["n_bits"]
        if not low <= n_bits_min <= n_bits_max <= high:
            raise ValueError(f"n_bits must satisfy {low} <= min <= max <= {high}")
        max_iter = int(payload.get("max_iter", cls.max_iter))
        if not LIMITS["max_iter"][0] <= max_iter <= LIMITS["max_iter"][1]:
            raise ValueError(f"max_iter must be in {LIMITS['max_iter']}")
        min_evals = int(payload.get("min_evals", cls.min_evals))
        if not LIMITS["min_evals"][0] <= min_evals <= LIMITS["min_evals"][1]:
            raise ValueError(f"min_evals must be in {LIMITS['min_evals']}")
        cv = int(payload.get("cv", cls.cv))
        if not LIMITS["cv"][0] <= cv <= LIMITS["cv"][1]:
            raise ValueError(f"cv must be in {LIMITS['cv']}")
        max_bit_width = payload.get("max_bit_width", cls.max_bit_width)
        if max_bit_width is not None:
            max_bit_width = int(max_bit_width)
            if not LIMITS["max_bit_width"][0] <= max_bit_width <= LIMITS["max_bit_width"][1]:
                raise ValueError(f"max_bit_width must be in {LIMITS['max_bit_width']} or null")
        max_latency_ms = payload.get("max_latency_ms", cls.max_latency_ms)
        if max_latency_ms is not None:
            max_latency_ms = float(max_latency_ms)
            if max_latency_ms <= 0:
                raise ValueError("max_latency_ms must be positive or null")
        p_error = payload.get("p_error", cls.p_error)
        if p_error is not None:
            p_error = float(p_error)
            lo, hi = LIMITS["p_error"]
            if not lo <= p_error <= hi:
                raise ValueError(f"p_error must be in [{lo}, {hi}] or null")
        error_mode = str(payload.get("error_mode", cls.error_mode))
        if error_mode not in ("p_error", "global_p_error"):
            raise ValueError("error_mode must be 'p_error' or 'global_p_error'")
        return cls(
            estimator=estimator,
            n_bits_min=n_bits_min,
            n_bits_max=n_bits_max,
            max_bit_width=max_bit_width,
            max_latency_ms=max_latency_ms,
            p_error=p_error,
            error_mode=error_mode,
            max_iter=max_iter,
            min_evals=min_evals,
            cv=cv,
            simulate=bool(payload.get("simulate", cls.simulate)),
            random_state=int(payload.get("random_state", cls.random_state)),
            extra=dict(payload.get("extra") or {}),
        )


def _validated_dataset(features: Any, target: Any) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(features, dtype=float)
    y = np.asarray(target)
    if X.ndim != 2:
        raise ValueError("features must be a 2-D array")
    rows, columns = X.shape
    if not LIMITS["min_rows"] <= rows <= LIMITS["max_rows"]:
        raise ValueError(f"dataset rows must be in [{LIMITS['min_rows']}, {LIMITS['max_rows']}]")
    if not 1 <= columns <= LIMITS["max_features"]:
        raise ValueError(f"dataset features must be in [1, {LIMITS['max_features']}]")
    if y.shape[0] != rows:
        raise ValueError("features and target disagree on the row count")
    if not np.all(np.isfinite(X)):
        raise ValueError("features contain NaN/inf; the search cannot compile them")
    return X, y


def run_experiment(
    features: Any,
    target: Any,
    spec: ExperimentSpec,
) -> dict[str, Any]:
    """Fit, compile and score a search, returning a JSON-safe leaderboard row.

    Args:
        features: 2-D numeric matrix.
        target: Labels or values, one per row.
        spec: Validated :class:`ExperimentSpec`.

    Returns:
        ``{experiment_id, created_at, spec, leaderboard, audit}``. The leaderboard's
        ``mode`` says which claim every accuracy came from.

    Raises:
        ValueError: On an invalid dataset or a spec the catalogue cannot honour.
        RuntimeError: When the search produced no fitted candidate.
    """
    X, y = _validated_dataset(features, target)
    from SKSurrogate.structsearch import Integer, Real

    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator(spec.estimator, n_bits=4)),
        ]
    )
    wrapper = FHEScoringPipeline(pipeline, simulate=spec.simulate)
    params: dict[str, Any] = {"fhe_n_bits": Integer(spec.n_bits_min, spec.n_bits_max)}
    if spec.p_error is not None:
        params["fhe_error_mode"] = spec.error_mode
        params["fhe_error_rate"] = Real(spec.p_error, spec.p_error)
    search = FHESurrogateSearch(
        estimator=wrapper,
        params=params,
        max_iter=spec.max_iter,
        min_evals=spec.min_evals,
        cv=spec.cv,
        max_bit_width=spec.max_bit_width,
        max_latency_ms=spec.max_latency_ms,
        require_compiled=spec.simulate,
        n_jobs=1,
        random_state=spec.random_state,
        checkpoint_dir=None,
    )
    search.fit(X, y)
    best = getattr(search, "best_estimator_", None)
    if best is None or getattr(best, "pipeline_", None) is None:
        raise RuntimeError(
            "the search produced no fitted candidate; lower the budgets or widen n_bits"
        )
    fitted = best.pipeline_
    task = "classifier" if getattr(fitted.fhe_estimator, "_estimator_type", "") == "classifier" \
        else "regressor"
    # The search refits the best candidate without compiling it; compile here so the
    # leaderboard's "simulate" column really is a simulated-circuit number (and so a
    # profile exists to report). A failed compile is a real answer, not a zero.
    if spec.simulate and not fitted.is_compiled:
        fitted.compile(X)
    simulated = (
        np.asarray(fitted.predict_simulate(X))
        if fitted.is_compiled and spec.simulate
        else np.asarray(fitted.predict_clear(X))
    )
    mode = "simulate" if fitted.is_compiled and spec.simulate else "clear"
    from sklearn.metrics import accuracy_score, r2_score

    simulated_accuracy = float(
        accuracy_score(y, simulated) if task == "classifier" else r2_score(y, simulated)
    )
    profile = circuit_profile(fitted)
    float_accuracy = None
    agreement = None
    if getattr(fitted, "has_float_path", lambda: False)():
        float_pred = np.asarray(fitted.predict_float(X))
        if task == "classifier":
            float_accuracy = float(accuracy_score(y, float_pred))
            agreement = float(np.mean(float_pred == simulated))
        else:
            float_accuracy = float(r2_score(y, float_pred))
            scale = float(np.std(float_pred)) or 1.0
            agreement = float(np.mean(np.abs(float_pred - simulated)) / scale)

    audit = search.to_audit_dict()
    n_bits = getattr(fitted.fhe_estimator, "n_bits", None)
    leaderboard = {
        "estimator": spec.estimator,
        "task": task,
        "n_bits": jsonable(n_bits),
        "max_integer_bit_width": profile.get("max_integer_bit_width"),
        "programmable_bootstrap_count": profile.get("programmable_bootstrap_count"),
        "accuracy_simulated": simulated_accuracy,
        "accuracy_float": float_accuracy,
        "float_vs_simulated": agreement,
        "mode": mode,
        "budget_violations": (audit.get("fhe") or {}).get("violations"),
    }
    return jsonable(
        {
            "experiment_id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "spec": asdict(spec),
            "leaderboard": leaderboard,
            "audit": {"fhe": (audit.get("fhe") or {})},
        }
    )
