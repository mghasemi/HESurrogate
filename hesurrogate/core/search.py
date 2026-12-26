"""FHE-aware search orchestration (implementation plan §2 Phase 2.5).

Three pieces, all of them thin on purpose:

* :class:`FHESurrogateSearch` — ``SurrogateRandomCV`` with the FHE half of the search
  space filled in by default, an :class:`~hesurrogate.core.objective.FHEObjective`
  enforcing circuit budgets, and a ``to_audit_dict()["fhe"]`` block that carries the
  bit-widths, ``p_error``, clear-vs-simulate delta and rejection counts.
* :func:`to_split_pipeline` — turn a fitted SKSurrogate ``Pipeline`` (what ``AML``
  produces) into a :class:`~hesurrogate.core.split.SplitFHEPipeline` without refitting.
* :class:`FHEAML` — ``AML`` restricted to structures that can be a split FHE pipeline:
  every predictive config entry must be a catalogue estimator, exactly one may appear in
  a sequence, and it must be terminal.

What this module does *not* claim
---------------------------------
``FHEAML``'s evolutionary search still scores structures **in plaintext** (that is what
``AML`` does — its inner ``SurrogateRandomCV`` fits a plain sklearn pipeline). Its job
here is structural screening: which transformer chains can legally end at an FHE
estimator. The FHE number for a retained structure comes from
:class:`FHESurrogateSearch` (or from re-scoring the split pipeline with an
:class:`~hesurrogate.core.objective.FHEObjective`), and every report says which of the
two produced it.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import is_classifier
from SKSurrogate.aml import AML
from SKSurrogate.structsearch import SurrogateRandomCV

from hesurrogate.adapters.catalog import get_catalog
from hesurrogate.core.evaluation import FHEPenalty
from hesurrogate.core.objective import FHEObjective, circuit_profile
from hesurrogate.core.search_space import (
    DEFAULT_SPACE,
    FHE_PARAM_PREFIX,
    FHEParameterSpace,
    fhe_domains,
    forbidden_rules,
)
from hesurrogate.core.split import SplitFHEPipeline

__all__ = [
    "FHESurrogateSearch",
    "default_metric_for",
    "to_split_pipeline",
    "FHEAML",
    "fhe_ml_config",
]


def default_metric_for(estimator: Any) -> str:
    """The metric a search should optimise when the caller names none.

    Accuracy for classifiers, R² for regressors — the same defaults sklearn's mixins use,
    so ``scoring=None`` cannot silently mean something else here.
    """
    inner = getattr(estimator, "_inner", None)
    target = inner() if callable(inner) else estimator
    return "accuracy" if is_classifier(target) else "r2"


class FHESurrogateSearch(SurrogateRandomCV):
    """``SurrogateRandomCV`` over ``SplitFHEPipeline`` candidates.

    The constructor mirrors every parameter of ``SurrogateRandomCV`` (so ``get_params``,
    ``clone`` and nesting keep working) and adds the FHE half:

    Args:
        space: :class:`~hesurrogate.core.search_space.FHEParameterSpace` supplying the
            default ``fhe_*`` domains and the structural forbidden rules. User-supplied
            ``params`` and ``forbidden`` are merged on top, not replaced.
        metric: Metric name for the :class:`FHEObjective` (ignored when ``scoring`` is
            already an ``FHEObjective``). Defaults to the estimator's task.
        max_bit_width, max_bootstrap_count, max_latency_ms, require_compiled, penalty:
            Forwarded to :class:`FHEObjective`.
        scoring: A metric name, ``None`` (task default) or an ``FHEObjective``. A bare
            scorer of another kind is refused: the budgets have to be enforced inside the
            scorer, and a scorer that cannot see the estimator cannot enforce them.
        n_jobs: Defaults to ``1``. Compilation is the dominant cost and concrete's
            compiler is already single-threaded, so parallel folds mostly thrash memory —
            and with worker processes the per-fold circuit telemetry cannot come back to
            the parent, which the audit block then reports as incomplete.

    Attributes:
        objective_: The :class:`FHEObjective` actually used (set by ``fit``).
        params_merged_: The parameter space handed to the search (set by ``fit``).
        forbidden_merged_: The structural rules handed to the search (set by ``fit``).
    """

    def __init__(
        self,
        estimator: Any = None,
        params: dict[str, Any] | None = None,
        scoring: Any = "auto",
        fit_params: dict[str, Any] | None = None,
        n_jobs: int = 1,
        refit: bool = True,
        cv: Any = None,
        verbose: int = 0,
        pre_dispatch: str = "2*n_jobs",
        error_score: Any = "raise",
        return_train_score: bool = True,
        max_iter: int = 50,
        min_evals: int = 25,
        regressor: Any = None,
        sampling: Any = None,
        radius: Any = None,
        contraction: float = 0.95,
        search_sphere: bool = False,
        optimizer: str = "scipy",
        scipy_solver: str = "SLSQP",
        task_name: str | None = None,
        checkpoint_dir: str | None = None,
        surrogate_fit_error: str = "degrade",
        warm_start: bool = True,
        Continue: bool = False,
        max_itr_no_prog: int = 10000,
        ineqs: Any = (),
        init: Any = None,
        time_limit: float | None = None,
        max_evals: int | None = None,
        random_state: int | None = None,
        cpu_limit: Any = None,
        memory_limit: Any = None,
        prune_threshold: float | None = None,
        min_partial_folds: int = 1,
        forbidden: Any = (),
        conditional: Any = (),
        continue_: Any = None,
        param_distributions: Any = None,
        n_iter: int | None = None,
        callbacks: Any = None,
        stop_check: Any = None,
        *,
        space: FHEParameterSpace | None = None,
        metric: str | None = None,
        max_bit_width: int | None = None,
        max_bootstrap_count: int | None = None,
        max_latency_ms: float | None = None,
        require_compiled: bool = True,
        penalty: float = FHEPenalty,
    ) -> None:
        # The FHE half of the space has to be in place *at construction*: SKSurrogate
        # validates the space inside its own __init__ and refuses to be built without
        # one. Only the knobs the estimator actually declares are injected — passing
        # `fhe_n_bits` to an estimator without that parameter fails at set_params time,
        # deep inside the search.
        space_used = space if space is not None else DEFAULT_SPACE
        declared = _declared_fhe_parameters(estimator)
        if not declared:
            raise ValueError(
                "FHESurrogateSearch needs an estimator that declares fhe_* parameters "
                "(a FHEScoringPipeline wrapping a SplitFHEPipeline). Without them the "
                "search cannot tune or compile anything, so it would tune only the "
                "estimator's own hyperparameters and every candidate would be plaintext."
            )
        merged: dict[str, Any] = {
            name: domain for name, domain in fhe_domains(space_used).items() if name in declared
        }
        merged.update(params or {})

        # Forward the SKSurrogate parameters verbatim. `sampling=None` means
        # "SKSurrogate's default" (CompactSample), so it is only passed when the caller
        # named a sampler — that keeps the default in exactly one place.
        forwarded: dict[str, Any] = dict(
            estimator=estimator,
            params=merged,
            scoring=None if isinstance(scoring, str) and scoring == "auto" else scoring,
            fit_params=fit_params,
            n_jobs=n_jobs,
            refit=refit,
            cv=cv,
            verbose=verbose,
            pre_dispatch=pre_dispatch,
            error_score=error_score,
            return_train_score=return_train_score,
            max_iter=max_iter,
            min_evals=min_evals,
            regressor=regressor,
            radius=radius,
            contraction=contraction,
            search_sphere=search_sphere,
            optimizer=optimizer,
            scipy_solver=scipy_solver,
            task_name=task_name,
            checkpoint_dir=checkpoint_dir,
            surrogate_fit_error=surrogate_fit_error,
            warm_start=warm_start,
            Continue=Continue,
            max_itr_no_prog=max_itr_no_prog,
            ineqs=ineqs,
            init=init,
            time_limit=time_limit,
            max_evals=max_evals,
            random_state=random_state,
            cpu_limit=cpu_limit,
            memory_limit=memory_limit,
            prune_threshold=prune_threshold,
            min_partial_folds=min_partial_folds,
            forbidden=forbidden,
            conditional=conditional,
            continue_=continue_,
            param_distributions=param_distributions,
            n_iter=n_iter,
            callbacks=callbacks,
            stop_check=stop_check,
        )
        if sampling is not None:
            forwarded["sampling"] = sampling
        super().__init__(**forwarded)
        self.space = space
        self.metric = metric
        self.max_bit_width = max_bit_width
        self.max_bootstrap_count = max_bootstrap_count
        self.max_latency_ms = max_latency_ms
        self.require_compiled = require_compiled
        self.penalty = penalty
        self._fhe_scoring_requested = scoring

    # ------------------------------------------------------------------- search
    def fit(self, X, y=None, **fit_params):
        """Merge the FHE space and budgets, then run the SKSurrogate search.

        A per-trial observer is attached to the callback list for the duration of the fit:
        ``SurrogateRandomCV`` notifies callbacks immediately after every candidate's folds
        are scored, which is the only point where the candidate record and the objective's
        fold ledger can be paired without guessing. The observer drains the new fold
        reports into :attr:`fhe_trials_`, one aggregated record per candidate.
        """
        self._prepare_fhe_search()
        self.fhe_trials_ = []
        self._fhe_trial_cursor_ = 0
        original = self.callbacks
        if original is None:
            wrapped = [self._record_fhe_trial]
        elif callable(original):
            wrapped = [original, self._record_fhe_trial]
        else:
            wrapped = [*original, self._record_fhe_trial]
        self.callbacks = wrapped
        try:
            return super().fit(X, y, **fit_params)
        finally:
            self.callbacks = original

    def _record_fhe_trial(self, event: dict[str, Any]) -> None:
        """Aggregate the objective's fold reports for one finished candidate trial."""
        logs = getattr(self, "fhe_trials_", None)
        if logs is None:
            return
        objective = getattr(self, "objective_", None)
        trial_log = getattr(objective, "trial_log", None) if objective is not None else None
        reports: list[dict[str, Any]] = []
        if isinstance(trial_log, list):
            start = int(getattr(self, "_fhe_trial_cursor_", 0))
            reports = list(trial_log[start:])
            self._fhe_trial_cursor_ = len(trial_log)
        logs.append(_aggregate_fhe_trial(event, reports))

    def _prepare_fhe_search(self) -> None:
        """Build the merged rules and the objective. Idempotent across refits."""
        space = self.space if self.space is not None else DEFAULT_SPACE
        self.space_used_ = space
        # `params` already carries the injected FHE domains (merged in __init__, because
        # SKSurrogate validates its space there); only the rules and the scorer are added
        # at fit time, where they belong.
        self.params_merged_ = dict(self.params or {})

        extra_rules = list(self.forbidden or ())
        existing = {getattr(rule, "__name__", None) for rule in extra_rules}
        merged_rules = extra_rules + [
            rule
            for rule in forbidden_rules(space)
            if getattr(rule, "__name__", None) not in existing
        ]
        self.forbidden_merged_ = merged_rules
        self.forbidden = merged_rules

        requested = self.scoring
        if requested is None:
            metric: Any = self.metric or default_metric_for(self.estimator)
            objective = FHEObjective(
                metric,
                max_bit_width=self.max_bit_width,
                max_bootstrap_count=self.max_bootstrap_count,
                max_latency_ms=self.max_latency_ms,
                require_compiled=self.require_compiled,
                penalty=self.penalty,
            )
        elif isinstance(requested, FHEObjective):
            objective = requested
        elif isinstance(requested, str):
            objective = FHEObjective(
                requested,
                max_bit_width=self.max_bit_width,
                max_bootstrap_count=self.max_bootstrap_count,
                max_latency_ms=self.max_latency_ms,
                require_compiled=self.require_compiled,
                penalty=self.penalty,
            )
        else:
            raise TypeError(
                "FHESurrogateSearch needs an FHEObjective (or a metric name) as `scoring`: "
                "the FHE budgets are enforced inside the scorer, and a scorer that only "
                "sees (y_true, y_pred) cannot read the circuit. Pass "
                "FHEObjective('accuracy', max_bit_width=...) instead of a make_scorer."
            )
        self.objective_ = objective
        self.scoring = objective

    # -------------------------------------------------------------------- audit
    def to_audit_dict(self) -> dict[str, Any]:
        """The schema-v2 audit bundle plus an ``fhe`` section (P2.5)."""
        audit = super().to_audit_dict()
        audit["fhe"] = self.fhe_audit_block()
        return audit

    def fhe_audit_block(self) -> dict[str, Any]:
        """FHE telemetry for the whole search, JSON-safe.

        Everything here is read off objects that exist in this process: the trial
        parameters from ``evaluation_history_`` (where per-trial circuit metrics are
        *not* available — those live in the worker that compiled the fold), the ledger of
        a single-process search, and the refitted best estimator's own telemetry.
        """
        space = getattr(self, "space_used_", None)
        objective = getattr(self, "objective_", None)
        history = list(getattr(self, "evaluation_history_", []) or [])
        penalty = getattr(objective, "penalty", self.penalty)

        trials: list[dict[str, Any]] = []
        for index, record in enumerate(history):
            params = record.get("params") or {}
            fhe_params = {
                key: _json_scalar(value)
                for key, value in params.items()
                if isinstance(key, str) and key.startswith(FHE_PARAM_PREFIX)
            }
            score = record.get("score")
            trials.append(
                {
                    "trial": index,
                    "status": record.get("status"),
                    # The search negates scores into a minimised loss, so a penalised
                    # trial appears as +|penalty|.
                    "penalised": score is not None and float(score) == -float(penalty),
                    "score": None if score is None else float(score),
                    "fhe_params": fhe_params,
                    "error": record.get("error"),
                }
            )

        block: dict[str, Any] = {
            "phase": "2.5",
            "evaluation_mode": "simulate",
            "search_space": {
                "parameters": sorted(fhe_domains(space) if space is not None else {}),
                "space": _json_scalar(asdict(space)) if space is not None else None,
                "forbidden_rules": [
                    getattr(rule, "__name__", repr(rule))
                    for rule in (getattr(self, "forbidden_merged_", ()) or ())
                ],
            },
            "objective": objective.to_dict() if objective is not None else None,
            "trials": {
                "n": len(trials),
                "invalid": sum(1 for row in trials if row["status"] == "invalid"),
                "failed": sum(1 for row in trials if row["status"] == "failed"),
                "pruned": sum(1 for row in trials if row["status"] == "pruned"),
                "penalised": sum(1 for row in trials if row["penalised"]),
                "penalty": penalty,
            },
            "per_trial": trials,
            "candidate_trials": list(getattr(self, "fhe_trials_", []) or []),
            "notes": [
                "per-trial circuit metrics are only collected when n_jobs=1; the search "
                "runs in worker processes otherwise and returns scores, not estimator state",
                "scores are simulated (fhe='simulate'); none of them is an encrypted result",
            ],
        }

        ledger = objective.ledger_summary() if objective is not None else {}
        n_jobs = getattr(self, "n_jobs", 1)
        block["per_fold_telemetry"] = {
            **ledger,
            "n_jobs": n_jobs,
            "complete": n_jobs == 1 and bool(ledger.get("n_folds_scored")),
        }

        block["best"] = self._best_fhe_state()
        return block

    def _best_fhe_state(self) -> dict[str, Any] | None:
        """Telemetry and circuit profile of the refitted best candidate, if any."""
        best = getattr(self, "best_estimator_", None)
        if best is None:
            return None
        getter = getattr(best, "get_fhe_telemetry", None)
        telemetry = dict(getter()) if callable(getter) else None
        return {
            "estimator": type(best).__name__,
            "telemetry": telemetry,
            "profile": circuit_profile(best),
            "calibration": (
                None
                if not telemetry
                else {
                    "n_rows": telemetry.get("calibration_n_rows"),
                    "fingerprint": telemetry.get("calibration_fingerprint"),
                }
            ),
        }

    def clear_vs_simulate_delta(self, X, y) -> dict[str, float] | None:
        """Accuracy/agreement shift between plaintext and simulated best model."""
        best = getattr(self, "best_estimator_", None)
        delta = getattr(best, "clear_vs_simulate_delta", None)
        if not callable(delta):
            return None
        return delta(X, y)


def _aggregate_fhe_trial(event: dict[str, Any], reports: list[dict[str, Any]]) -> dict[str, Any]:
    """One candidate trial: sampled params + aggregated per-fold circuit telemetry.

    ``event`` is the ``SurrogateRandomCV`` trial record; ``reports`` are the
    ``FHEObjective`` fold reports appended while that candidate was scored. ``cv_score``
    only carries a number when every scored fold was admissible — a partially rejected
    candidate is reported with its violation counts instead of a half-fold average.
    """
    params = event.get("params") or {}
    fhe_params = {
        str(key): _json_scalar(value)
        for key, value in params.items()
        if isinstance(key, str)
        and (
            key.startswith(FHE_PARAM_PREFIX)
            or key in {"max_depth", "n_estimators"}
            or key.endswith(("__max_depth", "__n_estimators"))
        )
    }
    admissible = [
        report
        for report in reports
        if report.get("outcome") == "scored" and report.get("metric_value") is not None
    ]
    rejected = [report for report in reports if report.get("violations")]
    scores = [float(report["metric_value"]) for report in admissible]
    bits = [
        int(report["max_integer_bit_width"])
        for report in reports
        if report.get("max_integer_bit_width") is not None
    ]
    pbs = [
        int(report["programmable_bootstrap_count"])
        for report in reports
        if report.get("programmable_bootstrap_count") is not None
    ]
    latency = [
        float(report["latency_ms_proxy"])
        for report in reports
        if report.get("latency_ms_proxy") is not None
    ]
    key_material = [
        int(report["serialized_key_material_bytes"])
        for report in reports
        if report.get("serialized_key_material_bytes") is not None
    ]
    violations: list[str] = []
    for report in rejected:
        for problem in report.get("violations") or []:
            text = str(problem)
            if text not in violations:
                violations.append(text)
    all_admissible = bool(reports) and len(admissible) == len(reports)
    return {
        "trial": event.get("trial"),
        "status": event.get("status"),
        "error": event.get("error"),
        "params": fhe_params,
        "during_samples": bool(event.get("duration") is not None),
        "folds_scored": len(reports),
        "folds_admissible": len(admissible),
        "folds_rejected": len(reports) - len(admissible),
        "cv_score": float(sum(scores) / len(scores)) if (all_admissible and scores) else None,
        "penalised": bool(reports) and not all_admissible,
        "max_integer_bit_width": max(bits) if bits else None,
        "programmable_bootstrap_count": max(pbs) if pbs else None,
        "latency_ms_proxy": float(sum(latency) / len(latency)) if latency else None,
        "serialized_key_material_bytes": max(key_material) if key_material else None,
        "overflow_count": sum(
            1
            for report in reports
            if any(str(item).startswith("bit_width") for item in (report.get("violations") or []))
        ),
        "compile_failure_count": sum(
            1
            for report in reports
            if any(
                str(item).startswith("compile_failed")
                for item in (report.get("violations") or [])
            )
        ),
        "violation_count": len(rejected),
        "violations": violations,
        "fhe_modes": sorted(
            {
                str(report.get("fhe_mode"))
                for report in reports
                if report.get("fhe_mode") is not None
            }
        ),
    }


def _declared_fhe_parameters(estimator: Any) -> set[str]:
    """The ``fhe_*`` parameter names the estimator actually accepts."""
    getter = getattr(estimator, "get_params", None)
    if not callable(getter):
        return set()
    try:
        names = getter(deep=False)
    except Exception:  # pragma: no cover - defensive: exotic estimators
        return set()
    return {
        name
        for name in names
        if isinstance(name, str) and name.startswith(FHE_PARAM_PREFIX)
    }


def _json_scalar(value: Any) -> Any:
    """Coerce numpy scalars so the audit block stays ``json.dumps``-able."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _json_scalar(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_scalar(item) for item in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


# --------------------------------------------------------------------- AML bridge
def to_split_pipeline(fitted: Any, X: Any) -> SplitFHEPipeline:
    """Wrap a fitted sklearn pipeline (e.g. from ``AML``) as a ``SplitFHEPipeline``.

    The steps are reused **as fitted** — nothing is refitted here, so the returned
    pipeline predicts exactly what ``fitted`` predicted. What this function *does* do is
    establish the state a split pipeline needs and a plain pipeline lacks: the client
    schema, the transformed width, the inputset bounds summary, and the boundary check.

    Args:
        fitted: A fitted object with ``steps`` whose last step is a catalogue estimator.
        X: Raw features, used only to compute the transformed width and inputset bounds.

    Raises:
        FHEBoundaryError: when the structure violates the client/server split (§1 of
            AGENTS.md): a non-transformer before the boundary, or a non-compilable
            terminal step.
    """
    steps = list(getattr(fitted, "steps", None) or [])
    if not steps:
        raise TypeError("to_split_pipeline needs a fitted pipeline with `steps`")

    split = SplitFHEPipeline(steps)
    problems = split.check_fhe_compatibility()
    if problems:
        from hesurrogate.core.split import FHEBoundaryError

        raise FHEBoundaryError(
            "this fitted pipeline cannot be a split FHE pipeline:\n  - "
            + "\n  - ".join(problems)
        )

    names = getattr(fitted, "feature_names_in_", None)
    split.client_feature_names_ = None if names is None else np.asarray(names, dtype=object)
    split.n_features_client_ = int(
        getattr(fitted, "n_features_in_", np.shape(X)[1] if np.ndim(X) > 1 else 1)
    )
    transformed = np.asarray(split.calibration_inputset(X), dtype=np.float64)
    split.n_features_transformed_ = int(transformed.shape[1])
    split.fhe_inputset_summary_ = {
        "min": transformed.min(axis=0).tolist(),
        "max": transformed.max(axis=0).tolist(),
        "n_rows": int(transformed.shape[0]),
    }
    split.fhe_circuit_ = None
    return split


def fhe_ml_config(
    fhe_estimators: Any = None,
    *,
    transformers: dict[str, dict[str, Any]] | None = None,
    params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build an ``AML`` config whose predictive entries are all catalogue estimators.

    Args:
        fhe_estimators: Catalogue names (e.g. ``["LogisticRegression"]``) or ``None`` for
            every classifier/regressor the catalogue allows. Classes are referenced by
            their concrete path, which is what ``AML`` expects as a config key.
        transformers: Extra config entries (dotted class path -> parameter domains).
        params: Per-estimator parameter domains, keyed by catalogue name. Estimators
            without an entry get the catalogue defaults (``n_bits`` only).
    """
    from SKSurrogate.structsearch import Integer

    catalog = get_catalog()
    if fhe_estimators is None:
        chosen = sorted(
            name
            for name, info in catalog.items()
            if set(info.tasks) & {"classification", "regression"}
        )
    else:
        chosen = list(fhe_estimators)
    unknown = [name for name in chosen if name not in catalog]
    if unknown:
        raise ValueError(
            f"{unknown} are not in the FHE estimator catalogue; the only estimators an AML "
            "terminal step may use are those concrete.ml can compile."
        )

    config: dict[str, dict[str, Any]] = dict(transformers or {})
    for name in chosen:
        info = catalog[name]
        domains = dict(params.get(name, {})) if params else {"n_bits": Integer(2, 8)}
        config[info.class_path] = domains
    return config


class FHEAML(AML):
    """``AML`` restricted to structures that can become a split FHE pipeline.

    Args:
        config: An ``AML`` config. Every predictive entry must be a catalogue estimator
            — :func:`fhe_ml_config` builds one.
        space: FHE parameter space used to fill in per-estimator defaults and to validate
            the terminal estimator's ``n_bits`` entry.
        **kwargs: Forwarded to :class:`SKSurrogate.aml.AML` (including ``callbacks``,
            which ``AML`` forwards to its inner ``SurrogateRandomCV``).

    Scores produced by this class are **plaintext structural scores**: ``AML``'s inner
    search fits a plain sklearn pipeline. Use :meth:`to_split_pipeline` to obtain the
    split pipeline for a retained structure, then
    :class:`~hesurrogate.core.search.FHESurrogateSearch` or an ``FHEObjective`` for the
    FHE number. ``to_audit_dict()["fhe"]`` states this so no reader can mistake them.
    """

    def __init__(self, config: dict[str, dict[str, Any]] | None = None, *, space=None, **kwargs):
        self.space = space
        # AML's `check_point` is a *path prefix* for one checkpoint file per candidate, and
        # its default ("./") drops `<TaskName>.pkl` into the current directory. Redirect it
        # to a dedicated directory so a search does not litter the working tree.
        if kwargs.get("check_point") is None:
            kwargs["check_point"] = "./.hesurrogate-checkpoints/"
        prefix = str(kwargs["check_point"])
        if prefix and not prefix.endswith(("/", "\\")):
            kwargs["check_point"] = prefix + "/"
        Path(kwargs["check_point"]).mkdir(parents=True, exist_ok=True)
        super().__init__(config=config, **kwargs)
        self._validate_fhe_config()

    # ---------------------------------------------------------------- structure
    def _fhe_estimator_keys(self) -> list[str]:
        """Config keys whose full class path is a catalogue estimator.

        Matched on the *dotted path*, never on the bare class name: ``sklearn.linear_model
        .LogisticRegression`` and ``concrete.ml.sklearn.LogisticRegression`` share a name
        and only the second can be compiled.
        """
        paths = {info.class_path: name for name, info in get_catalog().items()}
        return [
            key
            for key, kind in self.config_types.items()
            if kind in {"classifier", "regressor"} and key in paths
        ]

    def _validate_fhe_config(self) -> None:
        """Refuse a config whose predictive steps cannot cross the FHE boundary."""
        paths = {info.class_path for info in get_catalog().values()}
        predictive = [
            key for key, kind in self.config_types.items() if kind in {"classifier", "regressor"}
        ]
        if not predictive:
            raise ValueError(
                "FHEAML needs at least one classifier/regressor in `config`: a pipeline "
                "without a terminal model has nothing to compile."
            )
        foreign = [key for key in predictive if key not in paths]
        if foreign:
            raise ValueError(
                f"these predictive config entries are not FHE-compilable: {foreign}. "
                "FHEAML only builds pipelines whose terminal step can be compiled by "
                "concrete.ml; use fhe_ml_config(...) for the allowed set, or plain AML "
                "if a plaintext model is what you want."
            )

    def _validate_sequence(self, seq) -> bool:
        """Reject mutations that would break the client/server split.

        Two rules on top of ``AML``'s structural checks, both cheap and both about the
        split pipeline rather than about accuracy:

        * exactly one FHE estimator may appear — two would each need their own circuit
          and the boundary allows a single server-side terminal step;
        * it must be the last gene, because anything after an estimator is client-side
          post-processing of a prediction.
        """
        if not super()._validate_sequence(seq):
            return False
        fhe_keys = set(self._fhe_estimator_keys())
        positions = [index for index, key in enumerate(seq) if key in fhe_keys]
        if len(positions) > 1:
            return False
        return not positions or positions[0] == len(seq) - 1

    # ------------------------------------------------------------- conversion
    def to_split_pipeline(self, model: Any, X: Any) -> SplitFHEPipeline:
        """Wrap one retained/fitted AML pipeline as a ``SplitFHEPipeline``."""
        return to_split_pipeline(model, X)

    def split_pipelines(self, X: Any) -> dict[tuple[str, ...], SplitFHEPipeline]:
        """Every retained pipeline in this AML instance, keyed by its gene sequence."""
        results: dict[tuple[str, ...], SplitFHEPipeline] = {}
        for sequence, entry in (getattr(self, "models", None) or {}).items():
            model = entry[0] if isinstance(entry, tuple) else entry
            results[tuple(sequence)] = to_split_pipeline(model, X)
        return results

    # ------------------------------------------------------------------ audit
    def to_audit_dict(self) -> dict[str, Any]:
        """``AML``'s audit bundle plus the FHE boundary state of its structures."""
        audit = super().to_audit_dict()
        audit["fhe"] = {
            "phase": "2.5",
            "role": "structural screening only",
            "scores_are": "plaintext",
            "fhe_estimators": [key.rsplit(".", 1)[-1] for key in self._fhe_estimator_keys()],
            "rules": [
                "exactly one FHE estimator per sequence",
                "the FHE estimator must be the terminal gene",
            ],
            "callback_forwarding": "callbacks are forwarded to the inner SurrogateRandomCV",
            "split_pipeline_models": len(getattr(self, "models", {}) or {}),
        }
        return audit
