"""Nested cross-validation through the FHE pipeline boundary.

The outer score answers "what would this *procedure* — fit, compile, predict in
simulation — score on data it never saw?", so hyperparameter selection happens
inside every outer fold. That is expensive: each candidate circuit is compiled once
per inner fold, plus once more for the refit. The result therefore records the
number of compilations, which is the honest cost of the estimate.

Every score comes from ``predict_simulate`` through a
:class:`~hesurrogate.explain.predictor.SimulationPredictor`; calling the pipeline's
plaintext ``predict`` here would silently report a different model.

Boundary: fitting and compilation are plaintext/development-time; only the terminal
estimator is compiled, and the calibration inputset is a slice of the fold's training
rows, never the validation rows.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, StratifiedKFold

from hesurrogate.explain._data import jsonable
from hesurrogate.explain.predictor import SimulationPredictor

__all__ = ["NestedCVResult", "nested_cv_score"]

_DEFAULT_SCORING = {"classifier": "accuracy", "regressor": "r2"}


@dataclass
class NestedCVResult:
    """Outer-fold scores of a fit → compile → simulate procedure.

    Attributes:
        folds: Per-fold dicts with ``fold``, ``best_params``, ``inner_scores``,
            ``score`` and ``n_compilations``.
        mean_score: Mean outer score.
        std_score: Standard deviation of outer scores (``ddof=1`` when possible).
        scoring: Scorer name.
        mode: Prediction mode used for scoring (``"simulate"``).
        n_candidates: Candidates evaluated per inner fold.
        n_compilations: Total circuits compiled (the dominant cost).
        outer_splits: Number of outer folds.
        inner_splits: Number of inner folds.
        elapsed_seconds: Wall-clock time of the whole run.
    """

    folds: list[dict[str, Any]]
    mean_score: float
    std_score: float
    scoring: str
    mode: str
    n_candidates: int
    n_compilations: int
    outer_splits: int
    inner_splits: int
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def to_markdown(self) -> str:
        lines = [
            f"Nested CV: {self.scoring} = {self.mean_score:.6g} ± {self.std_score:.6g} "
            f"({self.outer_splits}×{self.inner_splits}, mode `{self.mode}`, "
            f"{self.n_compilations} compilations)",
            "",
            "| fold | best params | outer score |",
            "| ---: | :--- | ---: |",
        ]
        for fold in self.folds:
            params = ", ".join(f"{key}={value}" for key, value in fold["best_params"].items())
            lines.append(f"| {fold['fold']} | {params or '—'} | {fold['score']:.6g} |")
        return "\n".join(lines)


def _candidate_grid(param_grid: dict[str, list[Any]] | None) -> list[dict[str, Any]]:
    if not param_grid:
        return [{}]
    keys = list(param_grid)
    return [
        dict(zip(keys, values, strict=False))
        for values in itertools.product(*(param_grid[k] for k in keys))
    ]


def _resolve_task(y: np.ndarray, task: str | None) -> str:
    if task in ("classifier", "regressor"):
        return task
    if task not in (None, "auto"):
        raise ValueError(f"task must be 'auto', 'classifier' or 'regressor'; got {task!r}")
    unique = np.unique(y)
    if np.issubdtype(y.dtype, np.integer) and unique.size <= 10:
        return "classifier"
    return "regressor"


def _splitter(task: str, splits: int, seed: int):
    return (
        StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
        if task == "classifier"
        else KFold(n_splits=splits, shuffle=True, random_state=seed)
    )


def nested_cv_score(
    pipeline_factory: Callable[..., Any],
    X: Any,
    y: Any,
    param_grid: dict[str, list[Any]] | None = None,
    *,
    outer_splits: int = 3,
    inner_splits: int = 3,
    scoring: str | None = None,
    calibration_fraction: float = 0.25,
    min_calibration_rows: int = 16,
    compile_kwargs: dict[str, Any] | None = None,
    random_state: int = 0,
    task: str | None = "auto",
    strict: bool = False,
) -> NestedCVResult:
    """Nested CV of a ``fit → compile → predict(simulate)`` procedure.

    Args:
        pipeline_factory: Callable returning a fresh, **unfitted**
            ``SplitFHEPipeline`` for the given hyperparameters.
        X: Raw client-side features.
        y: Targets.
        param_grid: ``{name: [values]}``; the product is the candidate set. ``None``
            means one candidate with no overrides.
        outer_splits: Outer folds (the reported estimate).
        inner_splits: Inner folds used for selection.
        scoring: scikit-learn scorer; defaults to ``accuracy``/``r2`` by task.
        calibration_fraction: Fraction of a fold's training rows used as the
            compilation inputset (at least ``min_calibration_rows``, at most the
            training row count).
        min_calibration_rows: Lower bound for that inputset.
        compile_kwargs: Forwarded to ``SplitFHEPipeline.compile``.
        random_state: Seed for the folds.
        task: ``"auto"`` (integer labels with ≤ 10 classes ⇒ classifier),
            ``"classifier"`` or ``"regressor"``.
        strict: Re-raise candidate failures instead of recording them as ``-inf``.

    Returns:
        A :class:`NestedCVResult`. If every candidate fails in a fold, that fold's
        score is ``nan`` and its entry records the failure, rather than aborting the
        whole estimate.

    Raises:
        ValueError: On invalid fold counts or a calibration fraction outside (0, 1].
    """
    if int(outer_splits) < 2 or int(inner_splits) < 2:
        raise ValueError("outer_splits and inner_splits must be at least 2")
    if not 0.0 < float(calibration_fraction) <= 1.0:
        raise ValueError("calibration_fraction must be in (0, 1]")

    started = time.perf_counter()
    y_array = np.asarray(y).ravel()
    resolved_task = _resolve_task(y_array, task)
    scorer_name = scoring or _DEFAULT_SCORING[resolved_task]
    scorer = get_scorer(scorer_name)
    candidates = _candidate_grid(param_grid)
    X_array = np.asarray(X)
    compile_kwargs = dict(compile_kwargs or {})

    def _fit_compile_score(params: dict[str, Any], train_index, validation_index) -> float:
        pipeline = pipeline_factory(**params)
        pipeline.fit(_take(X, train_index), y_array[train_index])
        rows = int(train_index.size)
        calibration_rows = max(int(min_calibration_rows),
                               int(np.ceil(calibration_fraction * rows)))
        calibration_index = train_index[rng_calibration.choice(rows, size=min(calibration_rows,
                                                                              rows),
                                                              replace=False)]
        pipeline.compile(_take(X, calibration_index), **compile_kwargs)
        predictor = SimulationPredictor(pipeline, mode="simulate")
        return float(scorer(predictor, _take(X, validation_index), y_array[validation_index]))

    folds: list[dict[str, Any]] = []
    compilations = 0
    outer = _splitter(resolved_task, int(outer_splits), random_state)
    for fold_number, (train_index, test_index) in enumerate(outer.split(X_array, y_array)):
        rng_calibration = np.random.default_rng(random_state + fold_number)
        inner = _splitter(resolved_task, int(inner_splits), random_state + 1)
        inner_scores: dict[str, list[float]] = {}
        labels = [
            ", ".join(f"{key}={value}" for key, value in params.items()) or "default"
            for params in candidates
        ]
        failures: list[dict[str, Any]] = []
        for label, params in zip(labels, candidates, strict=True):
            scores: list[float] = []
            for inner_train, inner_validation in inner.split(X_array[train_index],
                                                             y_array[train_index]):
                try:
                    value = _fit_compile_score(
                        params,
                        train_index[inner_train],
                        train_index[inner_validation],
                    )
                    compilations += 1
                except Exception as error:  # trial outcome, not a crash (Phase 2.3)
                    if strict:
                        raise
                    failures.append(
                        {"candidate": label, "error": f"{type(error).__name__}: {error}"}
                    )
                    value = float("-inf")
                scores.append(value)
            inner_scores[label] = scores

        best_label = max(inner_scores, key=lambda key: float(np.mean(inner_scores[key])))
        best_params = dict(candidates[labels.index(best_label)])
        try:
            outer_score = _fit_compile_score(best_params, train_index, test_index)
        except Exception as error:
            if strict:
                raise
            failures.append({"candidate": best_label, "error": f"{type(error).__name__}: {error}"})
            outer_score = float("nan")
        compilations += 1
        folds.append(
            {
                "fold": fold_number,
                "best_params": best_params,
                "inner_scores": inner_scores,
                "score": outer_score,
                "n_train": int(train_index.size),
                "n_test": int(test_index.size),
                "failures": failures,
            }
        )

    scores = np.asarray([fold["score"] for fold in folds], dtype=float)
    mean_score = float(np.nanmean(scores)) if np.isfinite(scores).any() else float("nan")
    finite = scores[np.isfinite(scores)]
    std_score = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    return NestedCVResult(
        folds=folds,
        mean_score=mean_score,
        std_score=std_score,
        scoring=scorer_name,
        mode="simulate",
        n_candidates=len(candidates),
        n_compilations=compilations,
        outer_splits=int(outer_splits),
        inner_splits=int(inner_splits),
        elapsed_seconds=float(time.perf_counter() - started),
    )


def _take(X: Any, index: np.ndarray):
    """Positional row subset that preserves a frame."""
    return X.iloc[index] if hasattr(X, "iloc") else np.asarray(X)[index]
