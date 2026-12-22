"""FHE-aware experiment and compilation specs for the control plane (API plan §3).

This module is the one place where a JSON request becomes an ``FHESurrogateSearch`` and,
later, an ``FHECompilerStage`` run. It sits on the **plaintext search** side of the
boundary: the outer surrogate is plaintext, candidates are scored with
``fhe="simulate"``, and every number a row returns carries the mode that produced it
(``clear`` / ``simulate`` / ``execute``).

Two rules follow from the repo's measured facts and are enforced here rather than
documented and hoped for:

* **compilation only happens in a process's main thread** — every caller of
  :func:`run_search` / :func:`compile_bundle` must already be inside the job subsystem's
  spawned child (``isolation="process"``) or :func:`hesurrogate.control.worker.
  run_in_subprocess`;
* **a knob that cannot be honoured is refused before the work starts** — a
  ``rounding_threshold_bits`` request against a ``concrete.ml.sklearn`` terminal, or a
  ``ciphertext_format="tfhe-rs"`` request on the 2.10 pin, raises a named
  :class:`FHEInputError` instead of failing deep inside MLIR.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from hesurrogate.adapters.catalog import get_catalog, get_fhe_estimator
from hesurrogate.core.evaluation import FHEScoringPipeline
from hesurrogate.core.objective import circuit_profile
from hesurrogate.core.search import FHESurrogateSearch
from hesurrogate.core.search_space import FHEParameterSpace
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.explain._data import jsonable

from . import partitions as store

__all__ = [
    "FHEInputError",
    "FHESpec",
    "catalog_payload",
    "compile_bundle",
    "load_task_data",
    "run_search",
]


class FHEInputError(ValueError):
    """A request the library cannot honour, named before any work starts."""


#: Reused from the Phase-6 runner so the two endpoints cannot drift apart.
LIMITS = {
    "min_rows": 10,
    "max_rows": 20000,
    "max_features": 64,
    "n_bits": (2, 8),
    "max_iter": (1, 50),
    "min_evals": (1, 50),
    "cv": (2, 5),
    "max_bit_width": (4, 64),
    "error_rate": (1e-6, 0.5),
}

#: Estimators whose ``compile()`` accepts ``rounding_threshold_bits`` on concrete-ml 1.9.
ROUNDING_CAPABLE = (
    "TorchPTQAdapter",
    "BrevitasQATClassifier",
    "BrevitasQATRegressor",
    "ONNXFHEAdapter",
)

#: Ciphertext formats this pin can actually produce *and execute*.
CIPHERTEXT_FORMATS = ("concrete",)


@dataclass(frozen=True)
class FHESpec:
    """A validated experiment request.

    Attributes:
        estimator: Name from :func:`hesurrogate.adapters.catalog.get_catalog`.
        n_bits: Inclusive ``(low, high)`` range for input/weight quantisation.
        error_mode: ``p_error`` or ``global_p_error`` (never both — Concrete refuses it).
        error_rate: Fixed PBS error probability, or ``None`` to sample the FHE default
            range.
        rounding_bits: Candidate ``rounding_threshold_bits`` values; only adapters honour
            them, so a non-``None`` value against a sklearn terminal is refused.
        max_depth, n_estimators: Ranges for tree-shaped candidates (the cost drivers).
        max_bit_width: Hard accumulator budget; a candidate above it is penalised.
        max_latency_ms: Optional simulation-latency budget.
        cv, max_iter, min_evals: Search effort.
        evaluation_mode: ``simulate`` (default) or ``clear`` for a plaintext baseline.
        random_state: Seed for the sampler and the CV splitter.
        client_steps: Plaintext preprocessing chain, applied on the client side.
    """

    estimator: str = "LogisticRegression"
    strategy: str = "surrogate"
    max_generations: int = 3
    surrogate_itrs: int | None = None
    n_bits: tuple[int, int] = (2, 6)
    error_mode: str = "p_error"
    error_rate: float | None = None
    rounding_bits: tuple[int | None, ...] = (None,)
    max_depth: tuple[int, int] = (1, 6)
    n_estimators: tuple[int, int] = (1, 16)
    max_bit_width: int | None = 24
    max_latency_ms: float | None = None
    cv: int = 3
    max_iter: int = 4
    min_evals: int = 2
    evaluation_mode: str = "simulate"
    random_state: int = 0
    client_steps: tuple[str, ...] = ("StandardScaler",)
    model_params: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ validate
    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> FHESpec:
        """Validate a JSON payload into a spec.

        Raises:
            FHEInputError: On anything the stack cannot do — an unknown estimator, an
                out-of-range knob, ``rounding_threshold_bits`` on a sklearn terminal, or a
                ciphertext format this concrete-python pin cannot execute.
        """
        estimator = str(payload.get("estimator") or cls.estimator)
        catalog = get_catalog()
        if estimator not in catalog:
            raise FHEInputError(
                f"{estimator!r} is not in the FHE estimator catalogue; use one of {sorted(catalog)}"
            )

        # The FHE half stays separate from plaintext client preprocessing; strategy and
        # effort are validated before any dataset or job work happens.
        strategy = str(payload.get("strategy") or cls.strategy)
        if strategy not in ("surrogate", "eoa", "single"):
            raise FHEInputError("strategy must be one of 'surrogate', 'eoa', 'single'")
        max_generations = int(payload.get("max_generations", cls.max_generations))
        if not 1 <= max_generations <= 50:
            raise FHEInputError("max_generations must be in [1, 50]")
        surrogate_itrs_raw = payload.get("surrogate_itrs")
        surrogate_itrs = None if surrogate_itrs_raw is None else int(surrogate_itrs_raw)
        if surrogate_itrs is not None and not 1 <= surrogate_itrs <= 50:
            raise FHEInputError("surrogate_itrs must be in [1, 50] or null")

        space = payload.get("fhe_search_space") or {}
        low, high = LIMITS["n_bits"]
        n_bits_min = int(space.get("n_bits_min", cls.n_bits[0]))
        n_bits_max = int(space.get("n_bits_max", cls.n_bits[1]))
        if not low <= n_bits_min <= n_bits_max <= high:
            raise FHEInputError(f"n_bits must satisfy {low} <= min <= max <= {high}")

        error_mode = str(space.get("error_mode") or cls.error_mode)
        if error_mode not in ("p_error", "global_p_error"):
            raise FHEInputError("error_mode must be 'p_error' or 'global_p_error'")
        if space.get("p_error") is not None and space.get("global_p_error") is not None:
            raise FHEInputError(
                "send only one of p_error or global_p_error — Concrete refuses the pair"
            )
        fixed = space.get("p_error", space.get("global_p_error"))
        error_rate = None if fixed is None else float(fixed)
        if error_rate is not None:
            lo, hi = LIMITS["error_rate"]
            if not lo <= error_rate <= hi:
                raise FHEInputError(f"p_error must be in [{lo}, {hi}] or null")

        rounding = space.get("rounding_threshold_bits")
        if rounding is None:
            rounding_bits: tuple[int | None, ...] = (None,)
        else:
            values = rounding if isinstance(rounding, list) else [rounding]
            if estimator not in ROUNDING_CAPABLE:
                raise FHEInputError(
                    f"rounding_threshold_bits is only honoured by {list(ROUNDING_CAPABLE)}; "
                    f"the {estimator!r} terminal's compile() has no such parameter on "
                    "concrete-ml 1.9, so sampling it would only produce rejections"
                )
            rounding_bits = tuple(None if value is None else int(value) for value in values)

        depth = space.get("max_depth") or {}
        max_depth = (
            int(depth.get("min", cls.max_depth[0])),
            int(depth.get("max", cls.max_depth[1])),
        )
        trees = space.get("n_estimators") or {}
        n_estimators = (
            int(trees.get("min", cls.n_estimators[0])),
            int(trees.get("max", cls.n_estimators[1])),
        )
        if not 1 <= max_depth[0] <= max_depth[1] <= 32:
            raise FHEInputError("max_depth must satisfy 1 <= min <= max <= 32")
        if not 1 <= n_estimators[0] <= n_estimators[1] <= 512:
            raise FHEInputError("n_estimators must satisfy 1 <= min <= max <= 512")

        budget = payload.get("fhe_budget") or {}
        max_bit_width = budget.get("max_bit_width", cls.max_bit_width)
        if max_bit_width is not None:
            max_bit_width = int(max_bit_width)
            lo, hi = LIMITS["max_bit_width"]
            if not lo <= max_bit_width <= hi:
                raise FHEInputError(f"max_bit_width must be in [{lo}, {hi}] or null")
        max_latency_ms = budget.get("max_estimated_latency_ms")
        if max_latency_ms is not None:
            max_latency_ms = float(max_latency_ms)
            if max_latency_ms <= 0:
                raise FHEInputError("max_estimated_latency_ms must be positive or null")

        mode = str(payload.get("evaluation_mode") or cls.evaluation_mode)
        if mode not in ("simulate", "clear"):
            raise FHEInputError("evaluation_mode must be 'simulate' or 'clear'")

        effort = payload.get("search") or {}
        cv = int(effort.get("cv", cls.cv))
        if not LIMITS["cv"][0] <= cv <= LIMITS["cv"][1]:
            raise FHEInputError(f"cv must be in {LIMITS['cv']}")
        max_iter = int(effort.get("max_iter", cls.max_iter))
        if not LIMITS["max_iter"][0] <= max_iter <= LIMITS["max_iter"][1]:
            raise FHEInputError(f"max_iter must be in {LIMITS['max_iter']}")
        min_evals = int(effort.get("min_evals", cls.min_evals))
        if not LIMITS["min_evals"][0] <= min_evals <= LIMITS["min_evals"][1]:
            raise FHEInputError(f"min_evals must be in {LIMITS['min_evals']}")

        steps = payload.get("client_steps") or list(cls.client_steps)
        return cls(
            estimator=estimator,
            strategy=strategy,
            max_generations=max_generations,
            surrogate_itrs=surrogate_itrs,
            n_bits=(n_bits_min, n_bits_max),
            error_mode=error_mode,
            error_rate=error_rate,
            rounding_bits=rounding_bits,
            max_depth=max_depth,
            n_estimators=n_estimators,
            max_bit_width=max_bit_width,
            max_latency_ms=max_latency_ms,
            cv=cv,
            max_iter=max_iter,
            min_evals=min_evals,
            evaluation_mode=mode,
            random_state=int(payload.get("random_state", cls.random_state)),
            client_steps=tuple(str(step) for step in steps),
            model_params=dict(payload.get("model_params") or {}),
        )

    # ------------------------------------------------------------------- build
    def space(self) -> FHEParameterSpace:
        """The FHE half of the search space this spec describes."""
        return FHEParameterSpace(
            n_bits=self.n_bits,
            rounding_bits=self.rounding_bits,
            error_modes=(self.error_mode,),
            error_rate=(self.error_rate, self.error_rate)
            if self.error_rate is not None
            else FHEParameterSpace.error_rate,
            max_depth=self.max_depth,
            n_estimators=self.n_estimators,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe spec (tuples become lists)."""
        return jsonable(asdict(self))


def _client_steps(names: tuple[str, ...]):
    """Build the plaintext preprocessing chain, refusing anything unmeasured."""
    from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

    known = {
        "StandardScaler": StandardScaler,
        "MinMaxScaler": MinMaxScaler,
        "passthrough": FunctionTransformer,
    }
    steps = []
    for name in names:
        if name not in known:
            raise FHEInputError(
                f"unknown client step {name!r}; supported: {sorted(known)} "
                "(categorical encoders are not wired into the search yet — encode the "
                "partition first)"
            )
        steps.append((name.lower(), known[name]()))
    return steps


def build_pipeline(spec: FHESpec) -> SplitFHEPipeline:
    """Assemble a :class:`SplitFHEPipeline` from a spec (unfitted, uncompiled)."""
    steps = _client_steps(spec.client_steps)
    kwargs = dict(spec.model_params)
    kwargs.setdefault("n_bits", spec.n_bits[1])
    terminal = get_fhe_estimator(spec.estimator, **kwargs)
    steps.append(("estimator", terminal))
    return SplitFHEPipeline(steps)


def catalog_payload() -> dict[str, Any]:
    """The FHE-compilable estimator catalogue plus the search presets clients may post."""
    entries = []
    for name, info in sorted(get_catalog().items()):
        tasks = tuple(getattr(info, "tasks", ()) or ())
        entries.append(
            {
                "name": name,
                "family": getattr(info, "family", None),
                "tasks": list(tasks),
                "defaults": dict(getattr(info, "defaults", {}) or {}),
                "bit_width_params": list(getattr(info, "bit_width_params", ()) or ()),
                "rounding_capable": name in ROUNDING_CAPABLE,
                # Verbatim from the catalogue: a description of the traced op-graph, with
                # no timing or PBS-count claim (those need the compiled circuit).
                "fhe_notes": getattr(info, "fhe_notes", None),
            }
        )
    return {
        "estimators": entries,
        "limits": LIMITS,
        "client_steps": ["StandardScaler", "MinMaxScaler", "passthrough"],
        "evaluation_modes": ["simulate", "clear"],
        "presets": {
            "quick": {"search": {"max_iter": 2, "min_evals": 2, "cv": 2}},
            "balanced": {"search": {"max_iter": 6, "min_evals": 3, "cv": 3}},
            "thorough": {"search": {"max_iter": 20, "min_evals": 8, "cv": 5}},
        },
        "ciphertext_formats": list(CIPHERTEXT_FORMATS),
        "note": (
            "Scores are simulated-circuit numbers (fhe='simulate'). Encrypted execution "
            "is a separate claim and is only made by the release gates."
        ),
    }


# ---------------------------------------------------------------------- datasets
def load_task_data(
    task_name: str, partition: str = "train"
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Load one partition as the numeric matrix a split pipeline can fit.

    Args:
        task_name: Registry task name.
        partition: Partition to read.

    Returns:
        ``(X, y, feature_names, metadata)``. ``metadata`` carries the partition's SHA-256
        (the lineage an experiment row must echo) and the rows dropped for a missing label.

    Raises:
        FHEInputError: When there is no target, a non-numeric feature column, or a matrix
            outside the row/feature limits.
    """
    config = store.read_task_config(task_name)
    target = config.get("target")
    if not target:
        raise FHEInputError(
            f"task {task_name!r} has no target column; PUT /api/datasets/{task_name}/target first"
        )
    try:
        frame = store.load_partition(task_name, partition)
    except store.PartitionError as error:
        raise FHEInputError(str(error)) from error
    record = next(
        (item for item in store.list_partitions(task_name) if item.get("name") == partition), {}
    )
    if target not in frame.columns:
        raise FHEInputError(f"target {target!r} is missing from partition {partition!r}")

    ignored = set(config.get("ignored_columns") or [])
    features = [column for column in frame.columns if column != target and column not in ignored]
    non_numeric = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(frame[column])
        or pd.api.types.is_bool_dtype(frame[column])
    ]
    if non_numeric:
        raise FHEInputError(
            "the search fits numeric matrices only; these feature columns are not numeric: "
            f"{non_numeric}. Encode them (one-hot/ordinal) or add them to the ignored columns."
        )
    rows_before = int(len(frame))
    clean = frame.dropna(subset=[target])
    X = clean[features].to_numpy(dtype=float)
    labels = clean[target].to_numpy()
    if labels.dtype.kind in "OUS":
        # Concrete's tree/path compiler goes through Hummingbird, which refuses string
        # class labels ("Hummingbird currently supports only integer labels"), so the
        # target is factorised in a stable, sorted order and the mapping is recorded.
        codes, uniques = pd.factorize(pd.Series(labels))
        y = codes.astype(np.int64)
        label_map = {int(index): str(value) for index, value in enumerate(uniques)}
    elif labels.dtype.kind == "f" and np.all(np.isfinite(labels)) and np.all(
        labels == np.floor(labels)
    ):
        # A CSV round-trip makes every column float; whole numbers are labels (or an
        # integer-valued regression target, for which the cast is value-preserving).
        y = labels.astype(np.int64)
        label_map = None
    else:
        y = labels
        label_map = None
    rows, columns = X.shape
    if not LIMITS["min_rows"] <= rows <= LIMITS["max_rows"]:
        raise FHEInputError(
            f"partition rows must be in [{LIMITS['min_rows']}, {LIMITS['max_rows']}]"
        )
    if not 1 <= columns <= LIMITS["max_features"]:
        raise FHEInputError(f"feature count must be in [1, {LIMITS['max_features']}]")
    if not np.all(np.isfinite(X)):
        raise FHEInputError("features contain NaN/inf; the search cannot compile them")
    metadata = {
        "partition": partition,
        "partition_sha256": record.get("sha256"),
        "target": target,
        "target_dtype": str(y.dtype),
        "label_map": label_map,
        "features": features,
        "rows": rows,
        "rows_dropped_missing_target": rows_before - rows,
    }
    return X, y, features, metadata


# ------------------------------------------------------------------------ search
def _score(pipeline: SplitFHEPipeline, X: np.ndarray, y: np.ndarray, *, simulate: bool):
    """Return ``(accuracy_clear, accuracy_simulated, agreement, mode, task)``.

    ``accuracy_clear`` is concrete-ml's *quantised* graph with FHE disabled;
    ``accuracy_simulated`` is the compiled circuit replayed in the Virtual Library. The
    generator-legitimate float reference is ``predict_float`` when the pipeline has one.
    """
    from sklearn.metrics import accuracy_score, r2_score

    estimator = pipeline.fhe_estimator
    task = (
        "classifier" if getattr(estimator, "_estimator_type", "") == "classifier" else "regressor"
    )
    score = accuracy_score if task == "classifier" else r2_score
    clear = float(score(y, np.asarray(pipeline.predict_clear(X))))
    simulated = None
    agreement = None
    mode = "clear"
    if simulate and pipeline.is_compiled:
        simulated_pred = np.asarray(pipeline.predict_simulate(X))
        simulated = float(score(y, simulated_pred))
        mode = "simulate"
        agreement = float(
            np.mean(np.asarray(pipeline.predict_clear(X)).ravel() == simulated_pred.ravel())
        )
    return clear, simulated, agreement, mode, task


def run_search(
    task_name: str,
    spec: FHESpec,
    *,
    partition: str = "train",
    checkpoint_dir: str | None = None,
) -> dict[str, Any]:
    """Fit, compile and score a search; return one JSON-safe experiment row.

    Must run in a process's main thread (see the module docstring): the job subsystem's
    ``isolation="process"`` child or :func:`hesurrogate.control.worker.run_in_subprocess`.

    Args:
        task_name: Registry task name.
        spec: Validated experiment request.
        partition: Partition to fit on.
        checkpoint_dir: Where the search may write its resume state. Pass a per-job
            directory: with ``None`` SKSurrogate resumes ``<task_name>.pkl`` from the
            current working directory, and a spent checkpoint makes a second run return in
            0.00 s with an *unfitted* placeholder and ``best_score_ = -inf`` (measured).

    Raises:
        FHEInputError: When the dataset cannot be searched.
        RuntimeError: When every candidate failed (the row says which, and why).
    """
    from SKSurrogate.structsearch import Integer, Real

    from . import control

    X, y, features, metadata = load_task_data(task_name, partition)
    pipeline = build_pipeline(spec)
    if spec.strategy == "eoa":
        return jsonable(
            _run_eoa(task_name, spec, pipeline, X, y, features, metadata, checkpoint_dir)
        )
    wrapper = FHEScoringPipeline(pipeline, simulate=spec.evaluation_mode == "simulate")

    n_bits_range = spec.n_bits
    depth_range = spec.max_depth
    trees_range = spec.n_estimators
    max_iter = spec.max_iter
    min_evals = spec.min_evals
    if spec.strategy == "single":
        # One fixed pipeline: collapse every sampled range to its upper bound and run a
        # single-candidate search (CV-scored and refitted) so the row shape is identical.
        n_bits_range = (spec.n_bits[1], spec.n_bits[1])
        depth_range = (spec.max_depth[1], spec.max_depth[1])
        trees_range = (spec.n_estimators[1], spec.n_estimators[1])
        max_iter = 1
        min_evals = 1
    elif spec.surrogate_itrs is not None:
        max_iter = spec.surrogate_itrs

    params: dict[str, Any] = {"fhe_n_bits": Integer(*n_bits_range)}
    if spec.error_rate is not None:
        params["fhe_error_mode"] = spec.error_mode
        params["fhe_error_rate"] = Real(spec.error_rate, spec.error_rate)
    # Tree bounds are only searchable when the wrapped terminal declares them; the
    # wrapper's get_params names carry the full ``pipeline__<step>__<param>`` path.
    declared = set(wrapper.get_params(deep=True))
    depth_key = next(
        (key for key in declared if key == "max_depth" or key.endswith("__max_depth")), None
    )
    trees_key = next(
        (key for key in declared if key == "n_estimators" or key.endswith("__n_estimators")),
        None,
    )
    if depth_key is not None:
        params[depth_key] = Integer(*depth_range)
    if trees_key is not None:
        params[trees_key] = Integer(*trees_range)

    search = FHESurrogateSearch(
        estimator=wrapper,
        params=params,
        space=spec.space(),
        max_iter=max_iter,
        min_evals=min_evals,
        cv=spec.cv,
        max_bit_width=spec.max_bit_width,
        max_latency_ms=spec.max_latency_ms,
        require_compiled=spec.evaluation_mode == "simulate",
        n_jobs=1,
        random_state=spec.random_state,
        checkpoint_dir=checkpoint_dir,
        stop_check=control.stop_requested,
    )
    search.fit(X, y)
    best = getattr(search, "best_estimator_", None)
    fitted = getattr(best, "pipeline_", None)
    if fitted is None:
        raise RuntimeError(
            "no candidate survived the constraints; widen n_bits, raise max_bit_width, "
            "or relax the model bounds"
        )
    if spec.evaluation_mode == "simulate" and not fitted.is_compiled:
        fitted.compile(X)
    clear, simulated, agreement, mode, task_kind = _score(
        fitted, X, y, simulate=spec.evaluation_mode == "simulate"
    )
    profile = circuit_profile(fitted)
    audit = search.to_audit_dict()
    fhe_audit = audit.get("fhe") or {}
    n_bits = getattr(fitted.fhe_estimator, "n_bits", None)
    leaderboard = {
        "estimator": spec.estimator,
        "strategy": spec.strategy,
        "task": task_kind,
        "n_bits": jsonable(n_bits),
        "p_error": spec.error_rate,
        "error_mode": spec.error_mode,
        "rounding_threshold_bits": spec.rounding_bits,
        "max_integer_bit_width": profile.get("max_integer_bit_width"),
        "programmable_bootstrap_count": profile.get("programmable_bootstrap_count"),
        "accuracy_clear": clear,
        "accuracy_simulated": simulated,
        "clear_vs_simulated_delta": None if simulated is None else simulated - clear,
        "label_agreement": agreement,
        "mode": mode,
        "cv_folds": spec.cv,
        "budget_violations": (fhe_audit.get("objective") or {}).get("violations"),
        "overflow_failures": (fhe_audit.get("trials") or {}).get("failed"),
        "trials": {
            "n": (fhe_audit.get("trials") or {}).get("n"),
            "penalised": (fhe_audit.get("trials") or {}).get("penalised"),
            "pruned": (fhe_audit.get("trials") or {}).get("pruned"),
            "invalid": (fhe_audit.get("trials") or {}).get("invalid"),
        },
    }
    candidates = _candidate_rows(search, spec, leaderboard)
    row = {
        "experiment_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_name": task_name,
        "spec": spec.to_dict(),
        "dataset": metadata,
        "leaderboard": leaderboard,
        "candidates": candidates,
        "audit": {"fhe": fhe_audit},
        "features": features,
    }
    return jsonable(row)


def _candidate_rows(
    search: Any, spec: FHESpec, leaderboard: dict[str, Any]
) -> list[dict[str, Any]]:
    """One row per evaluated candidate: sampled FHE params, CV score and circuit telemetry.

    The per-trial aggregates come from ``FHESurrogateSearch.fhe_trials_`` (paired with the
    objective's fold ledger by the search's own observer). Only the refitted winner has
    clear-vs-simulated numbers; other candidates carry their simulated CV score and fold
    circuit counters, which is what the Pareto view plots.
    """
    rows: list[dict[str, Any]] = []
    for entry in getattr(search, "fhe_trials_", []) or []:
        params = entry.get("params") or {}
        bits = params.get("fhe_n_bits")
        depth = next(
            (
                value
                for key, value in params.items()
                if key.endswith("max_depth") or key == "max_depth"
            ),
            None,
        )
        trees = next(
            (
                value
                for key, value in params.items()
                if key.endswith("n_estimators") or key == "n_estimators"
            ),
            None,
        )
        summary = " -> ".join(spec.client_steps) + f" | {spec.estimator}"
        if bits is not None:
            summary += f" (n_bits={bits})"
        rows.append(
            {
                "trial": entry.get("trial"),
                "status": entry.get("status"),
                "params": params,
                "n_bits": bits,
                "max_depth": depth,
                "n_estimators": trees,
                "evaluation_mode": spec.evaluation_mode,
                "cv_score": entry.get("cv_score"),
                "folds_scored": entry.get("folds_scored"),
                "folds_admissible": entry.get("folds_admissible"),
                "folds_rejected": entry.get("folds_rejected"),
                "max_integer_bit_width": entry.get("max_integer_bit_width"),
                "programmable_bootstrap_count": entry.get("programmable_bootstrap_count"),
                "latency_ms_proxy": entry.get("latency_ms_proxy"),
                "overflow_count": entry.get("overflow_count"),
                "compile_failure_count": entry.get("compile_failure_count"),
                "violation_count": entry.get("violation_count"),
                "violations": entry.get("violations") or [],
                "penalised": bool(entry.get("penalised")),
                "pipeline_summary": summary,
                "clear_score": None,
                "simulated_refit_score": None,
                "clear_vs_simulated_delta": None,
                "is_best": False,
                "error": entry.get("error"),
            }
        )
    scored = [row for row in rows if row.get("cv_score") is not None]
    if scored:
        best_row = max(scored, key=lambda row: float(row["cv_score"]))
        best_row["is_best"] = True
        best_row["clear_score"] = leaderboard.get("accuracy_clear")
        best_row["simulated_refit_score"] = leaderboard.get("accuracy_simulated")
        best_row["clear_vs_simulated_delta"] = leaderboard.get("clear_vs_simulated_delta")
        if leaderboard.get("max_integer_bit_width") is not None:
            best_row["max_integer_bit_width"] = leaderboard.get("max_integer_bit_width")
        if leaderboard.get("programmable_bootstrap_count") is not None:
            best_row["programmable_bootstrap_count"] = leaderboard.get(
                "programmable_bootstrap_count"
            )
    return rows


def _run_eoa(
    task_name: str,
    spec: FHESpec,
    pipeline: Any,
    X: Any,
    y: Any,
    features: list[str],
    metadata: dict[str, Any],
    checkpoint_dir: str | None,
) -> dict[str, Any]:
    """EVOLUTIONARY structure search (``FHEAML``) with an FHE rescore of the winner.

    The evolutionary screen evaluates pipeline *structures* with plaintext scores (that is
    what ``AML`` does); the retained winner is converted to a ``SplitFHEPipeline``, compiled
    and scored with ``fhe='simulate'``. Every candidate row says which score it carries.
    """
    import tempfile

    from SKSurrogate.structsearch import Integer

    from hesurrogate.core.search import FHEAML, fhe_ml_config, to_split_pipeline

    transformer_paths = {
        "StandardScaler": "sklearn.preprocessing.StandardScaler",
        "MinMaxScaler": "sklearn.preprocessing.MinMaxScaler",
    }
    transformers = {
        transformer_paths[name]: {}
        for name in spec.client_steps
        if name in transformer_paths
    }
    terminal = pipeline.fhe_estimator
    terminal_params = terminal.get_params(deep=False)
    estimator_params: dict[str, Any] = {"n_bits": Integer(*spec.n_bits)}
    if "max_depth" in terminal_params:
        estimator_params["max_depth"] = Integer(*spec.max_depth)
    if "n_estimators" in terminal_params:
        estimator_params["n_estimators"] = Integer(*spec.n_estimators)
    config = fhe_ml_config(
        [spec.estimator],
        transformers=transformers,
        params={spec.estimator: estimator_params},
    )
    max_evals = spec.surrogate_itrs if spec.surrogate_itrs is not None else spec.max_iter
    checkpoint = checkpoint_dir or tempfile.mkdtemp(prefix="hesurrogate-eoa-")
    if not checkpoint.endswith(("/", "\\")):
        checkpoint = checkpoint + "/"
    info = get_catalog().get(spec.estimator)
    scoring = (
        "neg_root_mean_squared_error"
        if info is not None and set(info.tasks) == {"regression"}
        else "accuracy"
    )
    aml = FHEAML(
        config=config,
        length=2 if transformers else 1,
        scoring=scoring,
        cv=spec.cv,
        random_state=spec.random_state,
        verbose=0,
        n_jobs=1,
        max_evals=max_evals,
        min_random_evals=min(2, max_evals),
        check_point=checkpoint,
    )
    aml.fit(
        X,
        y,
        strategy="eoa",
        max_generations=spec.max_generations,
        # The admissible population is at most one transformer + the terminal estimator;
        # EOA refuses num_parents larger than the population.
        num_parents=2 if transformers else 1,
    )
    fitted = to_split_pipeline(aml.best_estimator_, X)
    if spec.evaluation_mode == "simulate" and not fitted.is_compiled:
        fitted.compile(X)
    clear, simulated, agreement, mode, task_kind = _score(
        fitted, X, y, simulate=spec.evaluation_mode == "simulate"
    )
    profile = circuit_profile(fitted)
    n_bits = getattr(fitted.fhe_estimator, "n_bits", None)

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(getattr(aml, "evaluation_history_", []) or []):
        sequence = item.get("pipeline") or []
        plaintext_score = None if item.get("score") is None else -float(item["score"])
        summary = " -> ".join(str(step).rsplit(".", 1)[-1] for step in sequence)
        rows.append(
            {
                "trial": index,
                "status": "complete" if plaintext_score is not None else "failed",
                "stage": "structure_screen",
                "params": {"fhe_estimator": summary.rsplit(" -> ", 1)[-1]},
                "n_bits": None,
                "max_depth": None,
                "n_estimators": None,
                "evaluation_mode": "plaintext",
                "cv_score": plaintext_score,
                "folds_scored": None,
                "folds_admissible": None,
                "folds_rejected": None,
                "max_integer_bit_width": None,
                "programmable_bootstrap_count": None,
                "latency_ms_proxy": None,
                "overflow_count": 0,
                "compile_failure_count": 0,
                "violation_count": 0,
                "violations": [],
                "penalised": False,
                "pipeline_summary": summary,
                "clear_score": plaintext_score,
                "simulated_refit_score": None,
                "clear_vs_simulated_delta": None,
                "is_best": False,
                "error": "; ".join(str(e) for e in (item.get("errors") or [])) or None,
            }
        )
    winner_summary = " -> ".join(spec.client_steps) + f" | {spec.estimator}"
    if n_bits is not None:
        winner_summary += f" (n_bits={n_bits})"
    rows.append(
        {
            "trial": "winner",
            "status": "complete",
            "stage": "fhe_rescore",
            "params": {"fhe_n_bits": jsonable(n_bits)},
            "n_bits": jsonable(n_bits),
            "max_depth": None,
            "n_estimators": None,
            "evaluation_mode": spec.evaluation_mode,
            "cv_score": None,
            "folds_scored": None,
            "folds_admissible": None,
            "folds_rejected": None,
            "max_integer_bit_width": profile.get("max_integer_bit_width"),
            "programmable_bootstrap_count": profile.get("programmable_bootstrap_count"),
            "latency_ms_proxy": None,
            "overflow_count": 0,
            "compile_failure_count": 0,
            "violation_count": 0,
            "violations": [],
            "penalised": False,
            "pipeline_summary": winner_summary,
            "clear_score": clear,
            "simulated_refit_score": simulated,
            "clear_vs_simulated_delta": None if simulated is None else simulated - clear,
            "is_best": True,
            "error": None,
        }
    )
    leaderboard = {
        "estimator": spec.estimator,
        "strategy": "eoa",
        "task": task_kind,
        "n_bits": jsonable(n_bits),
        "p_error": spec.error_rate,
        "error_mode": spec.error_mode,
        "rounding_threshold_bits": spec.rounding_bits,
        "max_integer_bit_width": profile.get("max_integer_bit_width"),
        "programmable_bootstrap_count": profile.get("programmable_bootstrap_count"),
        "accuracy_clear": clear,
        "accuracy_simulated": simulated,
        "clear_vs_simulated_delta": None if simulated is None else simulated - clear,
        "label_agreement": agreement,
        "mode": mode,
        "cv_folds": spec.cv,
        "budget_violations": None,
        "overflow_failures": None,
        "trials": {
            "n": len(rows),
            "structure_evals": len(rows) - 1,
            "penalised": 0,
            "pruned": 0,
            "invalid": sum(1 for row in rows if row["status"] == "failed"),
        },
        "note": (
            "EOA screened pipeline structures with plaintext CV scores (FHEAML); the "
            "winner was compiled and rescored with fhe='simulate'."
        ),
    }
    audit = aml.to_audit_dict()
    audit["fhe"] = {
        "strategy": "eoa",
        "structure_scores": "plaintext",
        "winner_rescore": mode,
        "structure_evals": len(rows) - 1,
        "winner_profile": profile,
        "aml_audit": audit.get("fhe"),
    }
    return {
        "experiment_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_name": task_name,
        "spec": spec.to_dict(),
        "dataset": metadata,
        "leaderboard": leaderboard,
        "candidates": rows,
        "audit": {"fhe": audit["fhe"]},
        "features": features,
    }


# ------------------------------------------------------------------- compilation
def compile_bundle(
    task_name: str,
    version: str,
    spec: FHESpec,
    *,
    calibration_partition: str = "calibration",
    target_partition: str = "train",
    n_verify_samples: int = 3,
    ciphertext_format: str = "concrete",
    rust_export: bool = False,
    verify_execute: bool = False,
    register: bool = True,
) -> dict[str, Any]:
    """Compile a spec into an ``.hebundle`` directory and register it as a candidate.

    Args:
        task_name: Registry task name.
        version: Requested bundle version (the directory name).
        spec: The pipeline to fit and compile.
        calibration_partition: Partition whose transformed rows form the inputset; falls
            back to ``target_partition`` when it does not exist (recorded in the result).
        target_partition: Partition to fit on.
        n_verify_samples: Rows the release gate compares across clear/simulate/execute.
        ciphertext_format: ``concrete`` only on this pin (``tfhe-rs`` is measured-broken
            and refused before the work starts).
        rust_export: Also emit the Rust crate scaffold.
        register: Register the bundle in ``HEModelRegistry`` as ``candidate``.

    Raises:
        FHEInputError: On a refused format, an unusable dataset, or an existing version.
    """
    from hesurrogate.bundle.he_bundle import HEModelBundle, verify_he_bundle
    from hesurrogate.bundle.registry import HEModelRegistry
    from hesurrogate.compiler.stage import FHECompilerStage

    if ciphertext_format not in CIPHERTEXT_FORMATS:
        raise FHEInputError(
            f"ciphertext_format {ciphertext_format!r} is refused on concrete-python 2.10: "
            "the TFHE-rs radix format compiles but predicts wrong labels and its bridge "
            "panics on this pin. Supported: "
            f"{list(CIPHERTEXT_FORMATS)} (see hesurrogate.adapters.tfhers)."
        )
    registry = HEModelRegistry(settings_registry_root())
    bundle_path = registry.bundle_path(task_name, version)
    if bundle_path.exists():
        raise FHEInputError(f"bundle {version!r} already exists for task {task_name!r}")

    X, y, features, metadata = load_task_data(task_name, target_partition)
    try:
        X_cal, _, _, calibration_meta = load_task_data(task_name, calibration_partition)
    except FHEInputError:
        X_cal = X
        calibration_meta = {**metadata, "partition": target_partition, "fallback": True}

    pipeline = build_pipeline(spec)
    # The stage requires a *fitted* pipeline: calibration transforms the inputset through
    # the fitted client preprocessor, which is exactly what enters the circuit.
    pipeline.fit(X, y)
    stage = FHECompilerStage(
        p_error=spec.error_rate if spec.error_mode == "p_error" else None,
        global_p_error=spec.error_rate if spec.error_mode == "global_p_error" else None,
        rounding_threshold_bits=(
            {"n_bits": spec.rounding_bits[-1], "method": "approximate"}
            if spec.rounding_bits and spec.rounding_bits[-1] is not None
            else None
        ),
    )
    result = stage.run(
        pipeline,
        X_cal,
        X,
        reference=X,
        max_rows=max(1, int(n_verify_samples)),
        compare_encrypted=verify_execute,
        repeats=2 if verify_execute else 1,
    )
    if not result.compilation.is_compiled:
        return jsonable(
            {
                "task_name": task_name,
                "version": version,
                "passed": False,
                "stage": result.to_dict(),
                "calibration": calibration_meta,
                "dataset": metadata,
                "message": "compilation failed; no bundle was written",
            }
        )

    clear, simulated, agreement, mode, task_kind = _score(pipeline, X, y, simulate=True)
    metrics = {
        "accuracy_clear": clear,
        "accuracy_simulated": simulated,
        "label_agreement": agreement,
        "metrics_mode": mode,
        "rows_scored": int(len(y)),
    }
    bundle = HEModelBundle(
        pipeline=pipeline,
        task_name=task_name,
        model_version=version,
        metrics=jsonable(metrics),
        stage=result,
        dataset_fingerprint=metadata.get("partition_sha256"),
        known_gaps=[
            "scores are simulated (fhe='simulate'); encrypted execution is a separate claim",
            f"calibration partition: {calibration_meta.get('partition')}",
        ],
        manifest_extra={
            "api": {
                "spec": spec.to_dict(),
                "calibration": calibration_meta,
                "dataset": metadata,
                "features": features,
            }
        },
    )
    if register:
        # `register` owns the write: it saves the bundle at the version path, verifies every
        # artifact and records the index entry, so the API never duplicates registry logic.
        version_registered = registry.register(bundle, rust_export=rust_export)
        bundle_path = registry.bundle_path(task_name, version_registered)
    else:
        bundle.save(bundle_path, rust_export=rust_export)
        version_registered = version
    verdict = verify_he_bundle(bundle_path)
    return jsonable(
        {
            "task_name": task_name,
            "version": version_registered,
            "passed": result.passed,
            "bundle": str(bundle_path),
            "verified": verdict.get("verified"),
            "manifest_digest": verdict.get("manifest_digest"),
            "target": verdict.get("target"),
            "stage": result.to_dict(),
            "metrics": metrics,
            "calibration": calibration_meta,
        }
    )


def settings_registry_root():
    """Registry root the control plane uses (imported lazily to avoid a cycle)."""
    from .config import settings

    return settings.registry_dir


def load_compiled_bundle(
    task_name: str,
    version: str,
    *,
    verify: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load a registered bundle with a **compiled** pipeline attached, for diagnostics.

    A compiled circuit cannot be pickled (ctypes), so a bundle loaded from disk carries the
    fitted quantised model and the manifest but *no* circuit. Simulation replays the circuit,
    so every diagnostic would raise "no compiled circuit" — true, but useless.

    This helper recompiles the recorded quantised model on the manifest's calibration
    partition (recorded at compile time) and says so in its second return value. That circuit
    is a **new compile of the same model**, not the recorded machine code: approximately
    rounded circuits are not reproducible across compiles, so the caller must report
    ``recompiled: true`` rather than claiming to describe the shipped circuit.

    Args:
        task_name: Registry task name.
        version: Registered version (or alias).
        verify: Verify every artifact digest while loading.

    Returns:
        ``(bundle, provenance)`` where ``provenance`` says whether the circuit was
        recompiled and on which partition.

    Raises:
        FHEInputError: When the calibration partition needed for the recompile is missing.
    """
    import json as _json

    from hesurrogate.bundle.he_bundle import manifest_path
    from hesurrogate.bundle.registry import HEModelRegistry

    registry = HEModelRegistry(settings_registry_root())
    try:
        bundle = registry.load_version(task_name, version, verify=verify)
    except KeyError as error:
        raise FHEInputError(str(error)) from error
    if bundle.pipeline.is_compiled:
        return bundle, {"recompiled": False}

    path = registry.bundle_path(task_name, version)
    recorded: dict[str, Any] = {}
    try:
        document = _json.loads(manifest_path(path).read_text(encoding="utf-8"))
        api_block = document.get("api") or {}
        recorded = api_block.get("calibration") or {}
        configuration = document.get("configuration") or {}
        recorded = recorded or (configuration.get("fhe") or {}).get("calibration") or {}
    except (OSError, ValueError):
        recorded = {}

    candidates = [recorded.get("partition"), "calibration", "train"]
    errors = []
    for partition in [name for name in candidates if name]:
        try:
            X_cal, _, _, _ = load_task_data(task_name, str(partition))
        except FHEInputError as error:
            errors.append(f"{partition}: {error}")
            continue
        compiled = bundle.recompile(X_cal)
        return compiled, {
            "recompiled": True,
            "calibration_partition": str(partition),
            "reason": (
                "a compiled circuit cannot be pickled, so the recorded quantised model was "
                "recompiled for these diagnostics; approximately rounded circuits are not "
                "reproducible across compiles"
            ),
        }
    raise FHEInputError(
        "cannot attach a circuit to this bundle: no usable calibration partition ("
        + "; ".join(errors)
        + ")"
    )
