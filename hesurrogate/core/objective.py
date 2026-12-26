"""Circuit profiling and multi-objective FHE scoring (implementation plan §2 Phase 2.4).

Two things live here, and they answer different questions:

* :func:`circuit_profile` reads a **compiled** circuit and reports what it costs —
  maximum integer bit-width, programmable-bootstrap and key-switch counts, op counts
  by MLIR operation, circuit complexity and the serialized key/input/output sizes.
* :class:`FHEObjective` turns a metric plus a budget into the number the surrogate
  search optimises: the metric when the budget holds, :data:`FHEPenalty` (a sentinel
  far below any real score) when it does not.

Where the numbers come from (and what they are *not*)
-----------------------------------------------------
Bit-widths, PBS counts and complexity are read from the compiled circuit's own
objects (``circuit.graph``, ``circuit.statistics``) — they are Concrete's lowering
results, not estimates of ours. Before compilation the traced op-graph contains no
programmable bootstrap at all (PBS nodes are inserted during lowering), so a profiler
that runs earlier than ``compile()`` can only report structure, never PBS counts.

**Latency is a proxy and is labelled as one.** :class:`FHEObjective` times
``predict_simulate`` on the validation fold and reports milliseconds per row. That is
the wall clock of *simulation*, which is not the wall clock of encrypted execution;
calling it "latency" without that qualifier would be the single easiest way to ship a
false claim. Nothing here measures encrypted inference — that is the Phase 3.3 gate
and Phase 8 benchmarks.

Why the objective is a scorer object and not ``make_scorer(fn)``
----------------------------------------------------------------
``sklearn.metrics.make_scorer`` only ever hands its function ``(y_true, y_pred)``, so a
``make_scorer``-wrapped constraint cannot see the fitted estimator — it cannot read
bit-widths, cannot tell a compiled circuit from a silent plaintext fallback, and would
happily reward a candidate whose circuit failed. This module therefore implements the
scorer protocol directly (``__call__(estimator, X, y)`` plus the ``_sign`` /
``_score_func`` attributes SKSurrogate's ``check_scoring_direction`` requires), which is
exactly how ``sklearn.model_selection._validation._fit_and_score`` invokes a scorer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from hesurrogate.core.evaluation import FHEPenalty

__all__ = ["circuit_profile", "FHEObjective", "METRIC_NAMES"]

#: Scalar entries of ``concrete.fhe.Circuit.statistics`` carried into the profile.
#: The ``*_per_parameter`` variants are keyed by ``LweSecretKeyParam`` objects and are
#: deliberately dropped: a profile has to be JSON-serializable to reach an audit record.
_STATISTICS_COUNTERS = (
    "programmable_bootstrap_count",
    "key_switch_count",
    "packing_key_switch_count",
    "clear_addition_count",
    "encrypted_addition_count",
    "clear_multiplication_count",
    "encrypted_negation_count",
)

_STATISTICS_SIZES = (
    "size_of_inputs",
    "size_of_outputs",
    "size_of_secret_keys",
    "size_of_bootstrap_keys",
    "size_of_keyswitch_keys",
)

#: Metric name -> (function, higher_is_better, needs_probabilities).
#: ``needs_probabilities`` metrics read ``predict_proba(X)[:, 1]`` (binary) or the full
#: matrix (multiclass) instead of labels; the scorer decides, so a caller never has to
#: remember which metric wants what.
METRIC_NAMES: dict[str, tuple[bool, bool]] = {
    "accuracy": (True, False),
    "balanced_accuracy": (True, False),
    "f1": (True, False),
    "precision": (True, False),
    "recall": (True, False),
    "roc_auc": (True, True),
    "r2": (True, False),
    "neg_mean_absolute_error": (False, False),
    "neg_root_mean_squared_error": (False, False),
}


def _resolve_circuit(target: Any) -> tuple[Any | None, str | None]:
    """Find the compiled circuit behind a pipeline/estimator/circuit, if any.

    Accepts a :class:`~hesurrogate.core.split.SplitFHEPipeline` (``fhe_circuit_``), a
    Concrete ML estimator (``fhe_circuit``), a
    :class:`~hesurrogate.core.evaluation.FHEScoringPipeline` (delegates to its fitted
    pipeline) or a raw ``concrete.fhe.Circuit``. Returns ``(None, name)`` when nothing
    was compiled, so the caller can report "not compiled" instead of fabricating zeros.
    """
    seen = 0
    node = target
    while node is not None and seen < 4:
        seen += 1
        if hasattr(node, "statistics") and hasattr(node, "graph"):
            return node, None
        if hasattr(node, "pipeline_"):  # FHEScoringPipeline
            node = node.pipeline_
            continue
        if hasattr(node, "fhe_circuit_"):
            estimator = getattr(node, "fhe_estimator", None)
            name = type(estimator).__name__ if estimator is not None else None
            return getattr(node, "fhe_circuit_", None), name
        if hasattr(node, "fhe_circuit"):
            return getattr(node, "fhe_circuit", None), type(node).__name__
        return None, type(target).__name__
    return None, type(target).__name__


def circuit_profile(target: Any, *, latency_ms_proxy: float | None = None) -> dict[str, Any]:
    """Describe the cost of a compiled circuit as a JSON-safe dict.

    Args:
        target: A ``SplitFHEPipeline``, ``FHEScoringPipeline``, Concrete ML estimator or
            ``concrete.fhe.Circuit``.
        latency_ms_proxy: Simulated wall clock per prediction, in milliseconds, if the
            caller measured it. Stored under ``latency_ms_proxy`` and never presented as
            encrypted latency.

    Returns:
        ``is_compiled=False`` plus the estimator name when no circuit exists; otherwise
        bit-width, PBS/key-switch/arithmetic counts, op counts, complexity, serialized
        sizes and the (optional) latency proxy.

    Side of the FHE boundary: this reads compiler metadata only. It touches no
    ciphertext and executes nothing.
    """
    circuit, estimator_name = _resolve_circuit(target)
    profile: dict[str, Any] = {
        "estimator": estimator_name,
        "is_compiled": circuit is not None,
        "max_integer_bit_width": None,
        "p_error": None,
        "global_p_error": None,
        "n_nodes": None,
        "op_counts": {},
        "n_inputs": None,
        "n_outputs": None,
        "complexity": None,
        "latency_ms_proxy": None if latency_ms_proxy is None else float(latency_ms_proxy),
        "latency_proxy_basis": (
            None
            if latency_ms_proxy is None
            else "simulated (fhe='simulate') wall clock per row; NOT encrypted latency"
        ),
    }
    # Fixed key set: an uncompiled circuit reports ``None`` rather than omitting a
    # counter, so a consumer never has to branch on the key's presence.
    profile.update({key: None for key in _STATISTICS_COUNTERS})
    profile.update({f"{key}_bytes": None for key in _STATISTICS_SIZES})
    if circuit is None:
        return profile

    stats = dict(getattr(circuit, "statistics", {}) or {})
    for key in _STATISTICS_COUNTERS:
        profile[key] = int(stats[key]) if key in stats else None
    for key in _STATISTICS_SIZES:
        value = stats.get(key)
        profile[f"{key}_bytes"] = int(value) if value is not None else None

    graph = circuit.graph
    profile["max_integer_bit_width"] = int(graph.maximum_integer_bit_width())
    profile["p_error"] = _as_float(getattr(circuit, "p_error", None))
    profile["global_p_error"] = _as_float(getattr(circuit, "global_p_error", None))
    profile["complexity"] = _as_float(stats.get("complexity"))
    profile["n_inputs"] = int(graph.inputs_count)
    profile["n_outputs"] = int(graph.outputs_count)

    nodes = list(graph.graph.nodes())
    profile["n_nodes"] = len(nodes)
    profile["op_counts"] = dict(
        sorted(Counter(node.operation.name for node in nodes).items())
    )
    return profile


def _as_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _serialized_key_material_bytes(profile: dict[str, Any]) -> int | None:
    """Theoretical key-material size from ``circuit.statistics`` (not a keygen measurement).

    Sum of ``size_of_bootstrap_keys_bytes`` and ``size_of_keyswitch_keys_bytes`` when the
    circuit is compiled and both counters are present; ``None`` otherwise. The circuit
    metadata reports 0 bootstraps for e.g. an affine logistic-regression circuit.
    """
    if not profile.get("is_compiled"):
        return None
    bootstrap_keys = profile.get("size_of_bootstrap_keys_bytes")
    keyswitch_keys = profile.get("size_of_keyswitch_keys_bytes")
    if bootstrap_keys is None or keyswitch_keys is None:
        return None
    return int(bootstrap_keys) + int(keyswitch_keys)


def _metric_function(name: str, *, n_classes: int, task: str) -> Callable[[Any, Any], float]:
    """Resolve a metric name to ``fn(y_true, y_pred)`` with the right averaging."""
    from sklearn import metrics

    if name in {"accuracy", "balanced_accuracy"}:
        return getattr(metrics, f"{name}_score")
    if name in {"f1", "precision", "recall"}:
        function = getattr(metrics, f"{name}_score")
        average = "binary" if task == "classification" and n_classes <= 2 else "macro"
        return lambda y, p: float(function(y, p, average=average, zero_division=0))
    if name == "r2":
        return lambda y, p: float(metrics.r2_score(y, p))
    # Loss metrics are returned *positive*; the direction lives in METRIC_NAMES and is
    # applied once, in `_metric_value`. Applying it here too flipped a loss into a reward.
    if name == "neg_mean_absolute_error":
        return lambda y, p: float(metrics.mean_absolute_error(y, p))
    if name == "neg_root_mean_squared_error":
        return lambda y, p: float(np.sqrt(metrics.mean_squared_error(y, p)))
    raise ValueError(
        f"unsupported metric {name!r}; choose one of {sorted(set(METRIC_NAMES) - {'roc_auc'})} "
        "or pass your own (y_true, y_pred) callable with greater_is_better=..."
    )


@dataclass
class _FoldReport:
    """One scorer invocation, as recorded in the objective's ledger."""

    outcome: str
    metric_value: float | None
    score: float
    violations: list[str] = field(default_factory=list)
    max_integer_bit_width: int | None = None
    programmable_bootstrap_count: int | None = None
    latency_ms_proxy: float | None = None
    fhe_mode: str | None = None
    serialized_key_material_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "metric_value": self.metric_value,
            "score": self.score,
            "violations": list(self.violations),
            "max_integer_bit_width": self.max_integer_bit_width,
            "programmable_bootstrap_count": self.programmable_bootstrap_count,
            "latency_ms_proxy": self.latency_ms_proxy,
            "fhe_mode": self.fhe_mode,
            "serialized_key_material_bytes": self.serialized_key_material_bytes,
        }


class FHEObjective:
    """A higher-is-better scorer that enforces FHE budgets on top of a metric.

    Args:
        metric: One of :data:`METRIC_NAMES`, or a callable ``(y_true, y_pred) -> float``.
        greater_is_better: Required for a custom callable — the search negates scores
            into losses, so an unlabelled direction silently inverts the optimisation.
        max_bit_width: Reject candidates whose compiled circuit exceeds this maximum
            integer bit-width. ``None`` disables the budget.
        max_bootstrap_count: Reject candidates whose circuit needs more programmable
            bootstraps than this (the dominant cost driver in TFHE).
        max_latency_ms: Reject candidates whose **simulated** wall clock per row exceeds
            this many milliseconds. A proxy budget, and the report says so.
        require_compiled: Reject a candidate whose circuit never compiled (the wrapper
            falls back to plaintext in that case; scoring that fallback as if it were
            the FHE model is the failure mode this flag exists to prevent).
        penalty: Score assigned to a rejected candidate. Must be below any achievable
            metric so a rejected candidate can never win.

    Attributes:
        trial_log: One :meth:`_FoldReport.to_dict` entry per call. Complete when the
            search runs in-process (``n_jobs=1``); with worker processes each worker
            keeps its own copy and this list stays empty — the audit block reports which
            case it is rather than pretending the ledger is complete.
    """

    #: SKSurrogate's ``check_scoring_direction`` requires a directed scorer; sklearn's
    #: ``_fit_and_score`` calls ``scorer(estimator, X, y)``. This object satisfies both,
    #: which ``make_scorer`` cannot (its function never sees the estimator).
    _sign = 1

    def __init__(
        self,
        metric: str | Callable[[Any, Any], float] = "accuracy",
        *,
        greater_is_better: bool | None = None,
        max_bit_width: int | None = None,
        max_bootstrap_count: int | None = None,
        max_latency_ms: float | None = None,
        require_compiled: bool = True,
        penalty: float = FHEPenalty,
    ) -> None:
        if isinstance(metric, str) and metric not in METRIC_NAMES:
            raise ValueError(f"unknown metric {metric!r}; known: {sorted(METRIC_NAMES)}")
        if callable(metric) and greater_is_better is None:
            raise ValueError(
                "a custom metric function needs greater_is_better=True/False: the search "
                "minimises the negated score, so an unlabelled direction would maximise a loss."
            )
        code = getattr(metric, "__code__", None)
        if callable(metric) and code is not None and code.co_argcount < 2:
            raise TypeError("a custom metric must accept (y_true, y_pred)")
        if penalty >= 0.0:
            raise ValueError(
                f"penalty must be negative (any real score beats it), got {penalty!r}. "
                "A 'positive penalty' would be a reward once the search negates the score."
            )
        self.metric = metric
        self.greater_is_better = greater_is_better
        self.max_bit_width = max_bit_width
        self.max_bootstrap_count = max_bootstrap_count
        self.max_latency_ms = max_latency_ms
        self.require_compiled = require_compiled
        self.penalty = float(penalty)
        self.trial_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------ scorer protocol
    @property
    def _score_func(self):
        """Declared callable, so ``check_scoring_direction`` can verify direction."""
        return self.__call__

    def __call__(self, estimator: Any, X: Any, y: Any = None) -> float:
        """Score one fitted candidate; returns the metric or the penalty."""
        report = self.score_fold(estimator, X, y)
        self.trial_log.append(report.to_dict())
        return report.score

    def score_fold(self, estimator: Any, X: Any, y: Any = None) -> _FoldReport:
        """Score one fitted candidate and return the full report (no ledger write)."""
        started = perf_counter()
        predictions = np.asarray(estimator.predict(X))
        elapsed_ms = 1000.0 * (perf_counter() - started)
        n_rows = max(int(np.shape(X)[0]), 1)
        latency_per_row = elapsed_ms / n_rows

        if y is None:
            raise ValueError(
                "FHEObjective needs y: a metric of predictions against nothing is undefined."
            )

        metric_value = self._metric_value(estimator, X, y, predictions)
        profile = circuit_profile(estimator, latency_ms_proxy=latency_per_row)
        telemetry = _telemetry_of(estimator)
        violations = self.violations(profile, telemetry, latency_per_row)
        key_material_bytes = _serialized_key_material_bytes(profile)

        if violations:
            return _FoldReport(
                outcome="rejected",
                metric_value=metric_value,
                score=self.penalty,
                violations=violations,
                max_integer_bit_width=profile.get("max_integer_bit_width"),
                programmable_bootstrap_count=profile.get("programmable_bootstrap_count"),
                latency_ms_proxy=latency_per_row,
                fhe_mode=telemetry.get("fhe_mode"),
                serialized_key_material_bytes=key_material_bytes,
            )
        return _FoldReport(
            outcome="scored",
            metric_value=metric_value,
            score=metric_value,
            violations=[],
            max_integer_bit_width=profile.get("max_integer_bit_width"),
            programmable_bootstrap_count=profile.get("programmable_bootstrap_count"),
            latency_ms_proxy=latency_per_row,
            fhe_mode=telemetry.get("fhe_mode"),
            serialized_key_material_bytes=key_material_bytes,
        )

    def violations(
        self,
        profile: dict[str, Any],
        telemetry: dict[str, Any],
        latency_ms_proxy: float | None = None,
    ) -> list[str]:
        """Every budget the candidate fails, as human-readable strings.

        Pure function of the profile/telemetry, so the rules are testable without
        compiling anything. An empty list means the candidate is admissible.
        """
        problems: list[str] = []
        if telemetry.get("failed"):
            problems.append(f"compile_failed: {telemetry.get('compile_error')}")
        if self.require_compiled and not profile.get("is_compiled"):
            problems.append("not_compiled: no circuit was produced for this candidate")
        if profile.get("is_compiled"):
            bits = profile.get("max_integer_bit_width")
            if self.max_bit_width is not None and bits is not None and bits > self.max_bit_width:
                problems.append(
                    f"bit_width {bits} exceeds budget {self.max_bit_width}"
                )
            pbs = profile.get("programmable_bootstrap_count")
            if (
                self.max_bootstrap_count is not None
                and pbs is not None
                and pbs > self.max_bootstrap_count
            ):
                problems.append(
                    f"programmable_bootstrap_count {pbs} exceeds budget "
                    f"{self.max_bootstrap_count}"
                )
        if (
            self.max_latency_ms is not None
            and latency_ms_proxy is not None
            and latency_ms_proxy > self.max_latency_ms
        ):
            problems.append(
                f"simulated latency proxy {latency_ms_proxy:.3f} ms/row exceeds budget "
                f"{self.max_latency_ms} ms/row (proxy, not encrypted latency)"
            )
        return problems

    # ----------------------------------------------------------------- metric side
    def _metric_value(
        self, estimator: Any, X: Any, y: Any, predictions: np.ndarray
    ) -> float:
        if callable(self.metric):
            value = float(self.metric(np.asarray(y), predictions))
        elif METRIC_NAMES[self.metric][1]:
            value = self._probability_metric(estimator, X, y)
        else:
            n_classes = len(np.unique(y))
            task = "classification" if _is_classifier(estimator) else "regression"
            value = _metric_function(self.metric, n_classes=n_classes, task=task)(
                np.asarray(y), predictions
            )
        return value if self._higher_is_better() else -value

    def _higher_is_better(self) -> bool:
        if callable(self.metric):
            return bool(self.greater_is_better)
        return METRIC_NAMES[str(self.metric)][0]

    def _probability_metric(self, estimator: Any, X: Any, y: Any) -> float:
        from sklearn.metrics import roc_auc_score

        if not hasattr(estimator, "predict_proba"):
            raise TypeError(
                f"{type(estimator).__name__} has no predict_proba, so metric "
                f"{self.metric!r} cannot be computed. Use a label metric (e.g. 'accuracy')."
            )
        proba = np.asarray(estimator.predict_proba(X))
        y = np.asarray(y)
        if proba.ndim == 2 and proba.shape[1] == 2:
            proba = proba[:, 1]
        try:
            return float(roc_auc_score(y, proba))
        except ValueError as exc:
            raise ValueError(
                f"roc_auc is undefined on this fold ({exc}); use 'accuracy' or "
                "'balanced_accuracy' when a fold may contain a single class."
            ) from None

    # -------------------------------------------------------------------- ledger
    def ledger_summary(self) -> dict[str, Any]:
        """Aggregate the in-process fold ledger into audit-ready counts."""
        reports = self.trial_log
        rejected = [report for report in reports if report["outcome"] == "rejected"]
        compiled = [
            report
            for report in reports
            if report["fhe_mode"] in {"simulate", "clear"} and not report["violations"]
        ]
        bits = [
            report["max_integer_bit_width"]
            for report in reports
            if report["max_integer_bit_width"] is not None
        ]
        return {
            "n_folds_scored": len(reports),
            "n_rejected": len(rejected),
            "n_scored": len(reports) - len(rejected),
            "n_compiled_and_admissible": len(compiled),
            "compile_failures": sum(
                1
                for report in rejected
                if any(v.startswith("compile_failed") for v in report["violations"])
            ),
            "overflow_rejections": sum(
                1
                for report in rejected
                if any(v.startswith("bit_width") for v in report["violations"])
            ),
            "max_integer_bit_width": None if not bits else {"min": min(bits), "max": max(bits)},
            "budgets": {
                "max_bit_width": self.max_bit_width,
                "max_bootstrap_count": self.max_bootstrap_count,
                "max_latency_ms": self.max_latency_ms,
                "require_compiled": self.require_compiled,
            },
            "penalty": self.penalty,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe description of the objective, for the audit export."""
        metric_name = (
            self.metric
            if isinstance(self.metric, str)
            else getattr(self.metric, "__name__", repr(self.metric))
        )
        return {
            "metric": metric_name,
            "greater_is_better": self._higher_is_better(),
            "max_bit_width": self.max_bit_width,
            "max_bootstrap_count": self.max_bootstrap_count,
            "max_latency_ms": self.max_latency_ms,
            "require_compiled": self.require_compiled,
            "penalty": self.penalty,
            "latency_is_proxy": True,
        }

    def __repr__(self) -> str:
        metric = self.metric if isinstance(self.metric, str) else "custom"
        return (
            f"FHEObjective(metric={metric!r}, max_bit_width={self.max_bit_width}, "
            f"max_bootstrap_count={self.max_bootstrap_count}, "
            f"max_latency_ms={self.max_latency_ms})"
        )


def _telemetry_of(estimator: Any) -> dict[str, Any]:
    """The FHE telemetry block of an estimator, tolerating a plain sklearn object."""
    getter = getattr(estimator, "get_fhe_telemetry", None)
    if callable(getter):
        return dict(getter() or {})
    return {}


def _is_classifier(estimator: Any) -> bool:
    from sklearn.base import is_classifier

    inner = getattr(estimator, "_inner", None)
    target = inner() if callable(inner) else estimator
    try:
        return bool(is_classifier(target))
    except Exception:  # pragma: no cover - defensive: exotic estimators
        return False
