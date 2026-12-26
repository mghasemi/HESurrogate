"""Measurement + report harness for the Honest FHE Benchmark (G2.2, protocol v1.0.1).

Invoked through the single CLI in ``benchmarks/honest_benchmark.py --run``. The parent
process launches one isolated subprocess per dataset (plus one guarded child per finalist
for encrypted execution), merges the per-dataset JSON results, computes the pre-registered
summary statistics and Pareto frontiers, and writes:

* ``benchmarks/honest_benchmark.json`` — full raw results (trials, finalists, sweep,
  encrypted execution, divergence, frontiers, summary);
* ``benchmarks/honest_benchmark.md`` — Markdown report regenerated from the JSON;
* ``docs/guides/honest-benchmark.md`` — published docs page regenerated from the JSON.

Every claim records its mode (``float`` / ``clear`` / ``simulate`` / ``execute``). No
number from ``simulate`` is presented as encrypted latency, and no keygen is run during
the searches.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from honest_benchmark import (
    ARMS,
    CV_FOLDS,
    DATASET_NAMES,
    DATASET_TASKS,
    ENVIRONMENT_PINS,
    EXECUTION,
    METRICS,
    MODEL_FAMILIES,
    PROTOCOL_VERSION,
    STATISTICS,
    TEST_FRACTION,
    dataset_index,
    load_dataset,
    protocol_document,
    split_indices,
    split_seed,
    verify_protocol,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SWEEP_N_BITS = ARMS["baseline"]["post_hoc"]["sweep_n_bits"]
STOCHASTIC_FAMILIES = {
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "XGBClassifier",
    "DecisionTreeRegressor",
    "RandomForestRegressor",
    "XGBRegressor",
}
FRONTIER_PAIRS = [
    ("accuracy_vs_latency", "latency_ms_proxy"),
    ("accuracy_vs_bit_width", "max_integer_bit_width"),
    ("accuracy_vs_bootstraps", "programmable_bootstrap_count"),
    ("accuracy_vs_key_material", "serialized_key_material_bytes"),
]


# --------------------------------------------------------------------- helpers
def _jsonify(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def _flat(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr


def _domain(spec: dict[str, Any]) -> Any:
    from SKSurrogate.structsearch import Integer, Real

    kind = spec["kind"]
    if kind == "int":
        return Integer(int(spec["low"]), int(spec["high"]))
    if kind == "log_uniform":
        return Real(float(spec["low"]), float(spec["high"]), scale="log")
    raise ValueError(f"unknown domain kind {kind!r}")


def _default_value(name: str, spec: dict[str, Any]) -> Any:
    kind = spec["kind"]
    low, high = spec["low"], spec["high"]
    if kind == "int":
        midpoint = int(round((low + high) / 2))
        return max(int(low), min(int(high), midpoint))
    if kind == "log_uniform":
        return float((float(low) * float(high)) ** 0.5)
    raise ValueError(f"unknown domain kind {kind!r}")


def _build_pipeline(
    task: str, family: str, model_params: dict[str, Any], n_bits: int, random_state: int
) -> Any:
    from sklearn.preprocessing import StandardScaler

    from hesurrogate.adapters.catalog import get_fhe_estimator
    from hesurrogate.core.split import SplitFHEPipeline

    spec = MODEL_FAMILIES[task][family]
    params = dict(model_params)
    params["n_bits"] = int(n_bits)
    params.update(spec.get("fixed", {}) or {})
    if family in STOCHASTIC_FAMILIES:
        params.setdefault("random_state", int(random_state))
    estimator = get_fhe_estimator(family, **params)
    return SplitFHEPipeline([("scaler", StandardScaler()), ("estimator", estimator)])


def _model_params_from(
    params: dict[str, Any], task: str, family: str, prefix: str
) -> dict[str, Any]:
    names = set(MODEL_FAMILIES[task][family]["space"])
    return {name: params[f"{prefix}{name}"] for name in names if f"{prefix}{name}" in params}


def _fhe_params_from(params: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if str(key).startswith("fhe_")}


def _metric_value(metric: str, task: str, y_true: np.ndarray, y_pred: Any) -> float:
    from sklearn import metrics

    y_true = _flat(y_true)
    y_pred = _flat(y_pred)
    if metric == "balanced_accuracy":
        return float(metrics.balanced_accuracy_score(y_true, y_pred))
    if metric == "accuracy":
        return float(metrics.accuracy_score(y_true, y_pred))
    if metric == "r2":
        return float(metrics.r2_score(y_true, y_pred.astype(float)))
    if metric == "neg_mean_absolute_error":
        return float(-metrics.mean_absolute_error(y_true, y_pred.astype(float)))
    raise ValueError(f"unsupported metric {metric!r}")


def _compute_metrics(task: str, y_true: np.ndarray, y_pred: Any) -> dict[str, float]:
    from sklearn import metrics

    y_true = _flat(y_true)
    y_pred = _flat(y_pred)
    if task == "classification":
        return {
            "balanced_accuracy": float(metrics.balanced_accuracy_score(y_true, y_pred)),
            "accuracy": float(metrics.accuracy_score(y_true, y_pred)),
        }
    y_pred = y_pred.astype(float)
    r2 = float(metrics.r2_score(y_true.astype(float), y_pred))
    mae = float(metrics.mean_absolute_error(y_true.astype(float), y_pred))
    return {"r2": r2, "mae": mae, "neg_mean_absolute_error": -mae}


def _seed_block(dataset: str) -> dict[str, int]:
    seed = split_seed(dataset)
    return {
        "split": seed,
        "cv": seed + 1,
        "search": seed + 2,
        "estimator_random_state": seed + 3,
    }


def _cv_splitter(task: str, seed: int) -> Any:
    from sklearn.model_selection import KFold, StratifiedKFold

    if task == "classification":
        return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)


# -------------------------------------------------------------------- searches
def _run_plaintext_family_search(
    *,
    dataset: str,
    task: str,
    family: str,
    X: np.ndarray,
    y: np.ndarray,
    cv: Any,
    metric: str,
    seeds: dict[str, int],
    ckpt_dir: Path,
) -> dict[str, Any]:
    from SKSurrogate.structsearch import SurrogateRandomCV

    spec = MODEL_FAMILIES[task][family]["space"]
    initial = {name: _default_value(name, domain) for name, domain in spec.items()}
    pipeline = _build_pipeline(task, family, initial, 4, seeds["estimator_random_state"])
    params = {f"estimator__{name}": _domain(domain) for name, domain in spec.items()}
    started = time.perf_counter()
    search = SurrogateRandomCV(
        estimator=pipeline,
        params=params,
        scoring=metric,
        cv=cv,
        max_iter=5,
        min_evals=5,
        random_state=seeds["search"],
        n_jobs=1,
        refit=True,
        checkpoint_dir=str(ckpt_dir),
        task_name=f"base_{dataset}_{family}",
    )
    search.fit(X, y)
    wall = time.perf_counter() - started
    history = list(getattr(search, "evaluation_history_", []) or [])
    trials: list[dict[str, Any]] = []
    for index, row in enumerate(history):
        raw = row.get("score")
        status = row.get("status")
        cv_score = None
        if raw is not None and status == "complete":
            cv_score = -float(raw)  # SKSurrogate minimises the negated metric
        params_full = row.get("params") or {}
        model_params = _model_params_from(params_full, task, family, "estimator__")
        trials.append(
            {
                "trial": index,
                "family": family,
                "params": _jsonify(params_full),
                "model_params": _jsonify(model_params),
                "cv_score": cv_score,
                "status": status,
                "error": row.get("error"),
                "fold_scores": _jsonify(row.get("fold_scores")),
                "duration_s": row.get("duration"),
            }
        )
    best_params = None
    best_score = None
    if getattr(search, "best_params_", None) is not None:
        best_params = _model_params_from(search.best_params_, task, family, "estimator__")
        if getattr(search, "best_score_", None) is not None:
            best_score = float(search.best_score_)
    return {
        "family": family,
        "status": "ok",
        "error": None,
        "wall_seconds": round(wall, 3),
        "n_trials": len(trials),
        "trials": trials,
        "best_params": _jsonify(best_params),
        "best_cv_score": best_score,
        "objective": "plaintext_primary_metric",
    }


def _run_fhe_family_search(
    *,
    dataset: str,
    task: str,
    family: str,
    X: np.ndarray,
    y: np.ndarray,
    cv: Any,
    metric: str,
    seeds: dict[str, int],
    ckpt_dir: Path,
) -> dict[str, Any]:
    from hesurrogate.core.evaluation import FHEScoringPipeline
    from hesurrogate.core.search import FHESurrogateSearch
    from hesurrogate.core.search_space import FHEParameterSpace

    spec = MODEL_FAMILIES[task][family]["space"]
    initial = {name: _default_value(name, domain) for name, domain in spec.items()}
    pipeline = _build_pipeline(task, family, initial, 4, seeds["estimator_random_state"])
    estimator = FHEScoringPipeline(pipeline)
    params = {f"pipeline__estimator__{name}": _domain(domain) for name, domain in spec.items()}
    space = FHEParameterSpace(
        n_bits=(2, 8),
        error_rate=(1e-4, 1e-1),
        error_modes=("p_error",),
        rounding_bits=(None,),
        comparison_budget=32,
    )
    started = time.perf_counter()
    search = FHESurrogateSearch(
        estimator=estimator,
        params=params,
        space=space,
        scoring=metric,
        cv=cv,
        max_iter=5,
        min_evals=5,
        random_state=seeds["search"],
        n_jobs=1,
        max_bit_width=24,
        max_bootstrap_count=128,
        max_latency_ms=None,
        require_compiled=True,
        checkpoint_dir=str(ckpt_dir),
        task_name=f"fhe_{dataset}_{family}",
    )
    search.fit(X, y)
    wall = time.perf_counter() - started
    history = list(getattr(search, "evaluation_history_", []) or [])
    fhe_trials = list(getattr(search, "fhe_trials_", []) or [])
    by_trial: dict[int, dict[str, Any]] = {}
    for position, record in enumerate(fhe_trials):
        trial_id = record.get("trial")
        if trial_id is None:
            trial_id = position
        by_trial[int(trial_id)] = record
    trials: list[dict[str, Any]] = []
    for index, row in enumerate(history):
        params_full = row.get("params") or {}
        model_params = _model_params_from(
            params_full, task, family, "pipeline__estimator__"
        )
        fhe_params = _fhe_params_from(params_full)
        telemetry = by_trial.get(index, {})
        raw = row.get("score")
        status = row.get("status")
        penalised = bool(telemetry.get("penalised"))
        cv_score = None if penalised else telemetry.get("cv_score")
        if cv_score is None and raw is not None and status == "complete" and not penalised:
            cv_score = -float(raw)
        trials.append(
            {
                "trial": index,
                "family": family,
                "params": _jsonify(params_full),
                "model_params": _jsonify(model_params),
                "fhe_params": _jsonify(fhe_params),
                "cv_score": None if cv_score is None else float(cv_score),
                "status": status,
                "error": row.get("error"),
                "penalised": penalised,
                "folds_scored": telemetry.get("folds_scored"),
                "folds_admissible": telemetry.get("folds_admissible"),
                "folds_rejected": telemetry.get("folds_rejected"),
                "max_integer_bit_width": telemetry.get("max_integer_bit_width"),
                "programmable_bootstrap_count": telemetry.get("programmable_bootstrap_count"),
                "latency_ms_proxy": telemetry.get("latency_ms_proxy"),
                "serialized_key_material_bytes": telemetry.get(
                    "serialized_key_material_bytes"
                ),
                "overflow_count": telemetry.get("overflow_count"),
                "compile_failure_count": telemetry.get("compile_failure_count"),
                "violation_count": telemetry.get("violation_count"),
                "violations": _jsonify(telemetry.get("violations")),
                "fhe_modes": _jsonify(telemetry.get("fhe_modes")),
                "fold_scores": _jsonify(row.get("fold_scores")),
                "duration_s": row.get("duration"),
            }
        )
    best_params = None
    best_cv = None
    if getattr(search, "best_params_", None) is not None:
        best_params = {
            "model_params": _model_params_from(
                search.best_params_, task, family, "pipeline__estimator__"
            ),
            "fhe_params": _fhe_params_from(search.best_params_),
        }
        if getattr(search, "best_score_", None) is not None:
            best_cv = float(search.best_score_)
    objective = getattr(search, "objective_", None)
    audit_counts = {
        "n_trials": len(trials),
        "penalised": sum(1 for t in trials if t["penalised"]),
        "failed": sum(1 for t in trials if t["status"] == "failed"),
        "invalid": sum(1 for t in trials if t["status"] == "invalid"),
    }
    return {
        "family": family,
        "status": "ok",
        "error": None,
        "wall_seconds": round(wall, 3),
        "n_trials": len(trials),
        "trials": trials,
        "best": _jsonify(best_params),
        "best_cv_score": best_cv,
        "objective_description": (
            _jsonify(objective.to_dict()) if objective is not None else None
        ),
        "counts": audit_counts,
    }


def _pick_best_plaintext(
    family_blocks: dict[str, dict[str, Any]], families: list[str]
) -> dict[str, Any] | None:
    best = None
    for family in families:
        block = family_blocks.get(family) or {}
        if block.get("status") != "ok":
            continue
        for trial in block.get("trials") or []:
            score = trial.get("cv_score")
            if score is None or trial.get("status") != "complete":
                continue
            candidate = {
                "family": family,
                "params": trial.get("model_params") or {},
                "cv_score": float(score),
                "trial": trial.get("trial"),
            }
            if best is None or candidate["cv_score"] > best["cv_score"]:
                best = candidate
    return best


def _pick_best_hesurrogate(
    family_blocks: dict[str, dict[str, Any]], families: list[str]
) -> dict[str, Any] | None:
    best = None
    for family in families:
        block = family_blocks.get(family) or {}
        if block.get("status") != "ok":
            continue
        for trial in block.get("trials") or []:
            if trial.get("status") != "complete" or trial.get("penalised"):
                continue
            score = trial.get("cv_score")
            if score is None:
                continue
            candidate = {
                "family": family,
                "model_params": trial.get("model_params") or {},
                "fhe_params": trial.get("fhe_params") or {},
                "cv_score": float(score),
                "trial": trial.get("trial"),
            }
            if best is None or candidate["cv_score"] > best["cv_score"]:
                best = candidate
    return best


# ------------------------------------------------------------------- finalists
def _probe_mode(pipeline: Any, X_exec: np.ndarray, mode: str, task: str) -> dict[str, Any]:
    probe: dict[str, Any] = {}
    if task == "classification":
        if mode == "simulate":
            labels = pipeline.predict_simulate(X_exec)
        elif mode == "clear":
            labels = pipeline.predict_clear(X_exec)
        elif mode == "float":
            labels = pipeline.predict_float(X_exec)
        else:
            raise ValueError(mode)
        probe["labels"] = _jsonify(_flat(labels).tolist())
        try:
            if mode == "simulate":
                proba = pipeline.predict_proba_with(X_exec, fhe="simulate")
            elif mode == "clear":
                proba = pipeline.predict_proba_with(X_exec, fhe="clear")
            else:
                proba = pipeline.predict_proba_float(X_exec)
            probe["proba"] = _jsonify(np.asarray(proba).tolist())
        except Exception:  # noqa: BLE001 - probabilities are optional
            probe["proba"] = None
    else:
        if mode == "simulate":
            values = pipeline.predict_simulate(X_exec)
        elif mode == "clear":
            values = pipeline.predict_clear(X_exec)
        elif mode == "float":
            values = pipeline.predict_float(X_exec)
        else:
            raise ValueError(mode)
        probe["values"] = _jsonify(_flat(values).astype(float).tolist())
    return probe


def _evaluate_finalist(
    *,
    task: str,
    family: str,
    model_params: dict[str, Any],
    n_bits: int,
    compile_kwargs: dict[str, Any],
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_exec: np.ndarray,
    seeds: dict[str, int],
    compile_repeats: int,
) -> tuple[dict[str, Any], Any | None, dict[str, Any]]:
    from hesurrogate.core.objective import circuit_profile

    repeats: list[dict[str, Any]] = []
    float_metrics = None
    clear_metrics = None
    float_error = None
    clear_error = None
    fit_s = None
    probe: dict[str, Any] = {}
    pipeline_for_bundle = None
    primary_name = METRICS[task]["primary"]

    for repeat in range(compile_repeats):
        started = time.perf_counter()
        pipeline = _build_pipeline(
            task, family, model_params, n_bits, seeds["estimator_random_state"]
        )
        try:
            pipeline.fit(X_dev, y_dev)
            fit_s = time.perf_counter() - started
        except Exception as exc:  # noqa: BLE001 - a failed fit is a result
            repeats.append(
                {
                    "repeat": repeat,
                    "status": "failed",
                    "stage": "fit",
                    "error": _err(exc),
                    "compile_s": None,
                    "metrics": None,
                    "profile": None,
                }
            )
            continue
        if repeat == 0:
            try:
                float_metrics = _compute_metrics(task, y_test, pipeline.predict_float(X_test))
                probe["float"] = _probe_mode(pipeline, X_exec, "float", task)
            except Exception as exc:  # noqa: BLE001
                float_error = _err(exc)
            try:
                clear_metrics = _compute_metrics(task, y_test, pipeline.predict_clear(X_test))
                probe["clear"] = _probe_mode(pipeline, X_exec, "clear", task)
            except Exception as exc:  # noqa: BLE001
                clear_error = _err(exc)
        record: dict[str, Any] = {
            "repeat": repeat,
            "status": "failed",
            "stage": "compile",
            "error": None,
            "compile_s": None,
            "metrics": None,
            "profile": None,
        }
        try:
            compile_started = time.perf_counter()
            pipeline.compile(X_dev, **compile_kwargs)
            record["compile_s"] = round(time.perf_counter() - compile_started, 4)
            record["profile"] = _jsonify(circuit_profile(pipeline))
            pred = pipeline.predict_simulate(X_test)
            record["metrics"] = _jsonify(_compute_metrics(task, y_test, pred))
            if repeat == 0:
                probe["simulate"] = _probe_mode(pipeline, X_exec, "simulate", task)
                pipeline_for_bundle = pipeline
            record["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - failed compile is a recorded result
            record["error"] = _err(exc)
        repeats.append(record)

    def _metric(repeat_block: dict[str, Any] | None, name: str) -> float | None:
        if not repeat_block or not repeat_block.get("metrics"):
            return None
        value = repeat_block["metrics"].get(name)
        return None if value is None else float(value)

    simulate_blocks = [r for r in repeats if r["repeat"] < len(repeats)]
    sim0 = simulate_blocks[0] if simulate_blocks else None
    sim1 = simulate_blocks[1] if len(simulate_blocks) > 1 else None
    primary = {
        "metric": primary_name,
        "float": None if float_metrics is None else float(float_metrics[primary_name]),
        "clear": None if clear_metrics is None else float(clear_metrics[primary_name]),
        "simulate": _metric(sim0, primary_name),
        "simulate_repeat_1": _metric(sim1, primary_name),
    }
    ok = sim0 is not None and sim0.get("status") == "ok" and primary["simulate"] is not None
    simulate_metric_names = (
        ["balanced_accuracy", "accuracy"] if task == "classification" else ["r2", "mae"]
    )
    metrics_payload: dict[str, Any] = {
        "float": None if float_metrics is None else _jsonify(float_metrics),
        "clear": None if clear_metrics is None else _jsonify(clear_metrics),
        "simulate": {
            "repeat_0": None if sim0 is None else sim0.get("metrics"),
            "repeat_1": None if sim1 is None else sim1.get("metrics"),
        },
        "simulate_metric_names": simulate_metric_names,
    }
    block: dict[str, Any] = {
        "status": "ok" if ok else "failed",
        "error": None if ok else (sim0 or {}).get("error") or "finalist did not compile",
        "family": family,
        "model_params": _jsonify(model_params),
        "n_bits": int(n_bits),
        "compile_kwargs": _jsonify(compile_kwargs),
        "fit_s": None if fit_s is None else round(fit_s, 4),
        "float_error": float_error,
        "clear_error": clear_error,
        "primary": _jsonify(primary),
        "metrics": _jsonify(metrics_payload),
        "compile_repeats": _jsonify(repeats),
        "profiles": {
            "repeat_0": None if sim0 is None else sim0.get("profile"),
            "repeat_1": None if sim1 is None else sim1.get("profile"),
        },
        "compile_seconds": {
            "repeat_0": None if sim0 is None else sim0.get("compile_s"),
            "repeat_1": None if sim1 is None else sim1.get("compile_s"),
        },
    }
    return block, pipeline_for_bundle, probe


def _evaluate_sweep_point(
    *,
    task: str,
    family: str,
    model_params: dict[str, Any],
    n_bits: int,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    cv: Any,
    metric: str,
    seeds: dict[str, int],
) -> dict[str, Any]:
    from hesurrogate.core.objective import circuit_profile

    folds = list(cv.split(X_dev, y_dev))
    scores: list[float] = []
    latencies: list[float] = []
    bits: list[int] = []
    pbs: list[int] = []
    key_bytes: list[int] = []
    compile_s: list[float] = []
    errors: list[str] = []
    first_profile = None
    for fold_index, (train_idx, val_idx) in enumerate(folds):
        try:
            pipeline = _build_pipeline(
                task, family, model_params, n_bits, seeds["estimator_random_state"]
            )
            pipeline.fit(X_dev[train_idx], y_dev[train_idx])
            started = time.perf_counter()
            pipeline.compile(X_dev[train_idx])
            compile_s.append(time.perf_counter() - started)
            profile = circuit_profile(pipeline)
            if first_profile is None:
                first_profile = _jsonify(profile)
            started = time.perf_counter()
            pred = pipeline.predict_simulate(X_dev[val_idx])
            elapsed_ms = 1000.0 * (time.perf_counter() - started) / max(len(val_idx), 1)
            scores.append(_metric_value(metric, task, y_dev[val_idx], pred))
            latencies.append(elapsed_ms)
            if profile.get("max_integer_bit_width") is not None:
                bits.append(int(profile["max_integer_bit_width"]))
            if profile.get("programmable_bootstrap_count") is not None:
                pbs.append(int(profile["programmable_bootstrap_count"]))
            keys = [
                profile.get("size_of_bootstrap_keys_bytes"),
                profile.get("size_of_keyswitch_keys_bytes"),
            ]
            if all(value is not None for value in keys):
                key_bytes.append(int(sum(int(v) for v in keys)))
        except Exception as exc:  # noqa: BLE001 - failed sweep point is recorded
            errors.append(f"fold {fold_index}: {_err(exc)}")
    if errors or not scores:
        return {
            "n_bits": int(n_bits),
            "status": "failed",
            "error": "; ".join(errors)[:500] or "no folds scored",
            "dev_cv_simulate_score": None,
            "latency_ms_proxy": None,
            "max_integer_bit_width": max(bits) if bits else None,
            "programmable_bootstrap_count": max(pbs) if pbs else None,
            "serialized_key_material_bytes": max(key_bytes) if key_bytes else None,
            "compile_s_mean": None,
            "fold_scores": scores,
            "profile": first_profile,
        }
    return {
        "n_bits": int(n_bits),
        "status": "ok",
        "error": None,
        "dev_cv_simulate_score": float(statistics.mean(scores)),
        "latency_ms_proxy": float(statistics.mean(latencies)),
        "max_integer_bit_width": max(bits) if bits else None,
        "programmable_bootstrap_count": max(pbs) if pbs else None,
        "serialized_key_material_bytes": max(key_bytes) if key_bytes else None,
        "compile_s_mean": float(statistics.mean(compile_s)) if compile_s else None,
        "fold_scores": _jsonify(scores),
        "profile": first_profile,
    }


# --------------------------------------------------------- encrypted execution
def _peak_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                return round(float(parts[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def _process_rss_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    except OSError:
        return None
    return None


def _execution_child(spec_path: str) -> int:
    from hesurrogate.runtime.client import HEModelClient
    from hesurrogate.runtime.protocol import RemoteResponse
    from hesurrogate.runtime.server import HEModelServer

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    X = np.asarray(spec["X"], dtype=float)
    out_path = Path(spec["out_path"])
    workdir = Path(spec["workdir"])
    classes = spec.get("classes")
    task = spec.get("task")
    out: dict[str, Any] = {"runs": [], "task": task}

    def _write() -> None:
        out_path.write_text(json.dumps(_jsonify(out), indent=2, sort_keys=True) + "\n")

    for keygen_index in range(int(spec.get("keygens", 2))):
        run: dict[str, Any] = {"keygen_index": keygen_index, "status": "failed"}
        try:
            key_dir = workdir / f"keys-{keygen_index}"
            client = HEModelClient(spec["bundle_path"], key_dir=key_dir)
            started = time.perf_counter()
            client.generate_keys(force=True)
            keygen_s = time.perf_counter() - started
            evaluation_keys_bytes = len(client.evaluation_keys())
            server = HEModelServer(spec["bundle_path"])
            rows: list[dict[str, Any]] = []
            for row_index in range(X.shape[0]):
                started = time.perf_counter()
                request = client.prepare_request(X[row_index : row_index + 1])
                encrypt_s = time.perf_counter() - started
                started = time.perf_counter()
                response = server.run(request.evaluation_keys, request.payloads)
                evaluate_s = time.perf_counter() - started
                started = time.perf_counter()
                values = client.decrypt(
                    RemoteResponse(tuple(response)), n_rows=1
                )
                decrypt_s = time.perf_counter() - started
                flat = _flat(values).astype(float).tolist()
                label = None
                if task == "classification" and classes:
                    if len(flat) == len(classes):
                        label = int(classes[int(np.argmax(flat))])
                rows.append(
                    {
                        "row": row_index,
                        "encrypt_s": round(encrypt_s, 6),
                        "evaluate_s": round(evaluate_s, 6),
                        "decrypt_s": round(decrypt_s, 6),
                        "ciphertext_bytes": int(
                            sum(len(payload) for payload in request.payloads)
                        ),
                        "outputs": flat,
                        "label": label,
                    }
                )
            run = {
                "keygen_index": keygen_index,
                "status": "ok",
                "keygen_s": round(keygen_s, 4),
                "evaluation_keys_bytes": int(evaluation_keys_bytes),
                "rows": rows,
                "peak_rss_mb": _peak_rss_mb(),
            }
        except Exception as exc:  # noqa: BLE001 - recorded encrypted failure
            run = {
                "keygen_index": keygen_index,
                "status": "failed",
                "error": _err(exc),
                "peak_rss_mb": _peak_rss_mb(),
            }
        out["runs"].append(run)
        _write()
    return 0


def _run_child_with_guard(
    spec_path: Path,
    out_path: Path,
    *,
    memory_guard_gb: float,
    timeout_s: float,
) -> dict[str, Any]:
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    proc = subprocess.Popen(
        [sys.executable, script, "--execution-child", str(spec_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
    )
    started = time.perf_counter()
    peak_mb = 0.0
    guard_killed = False
    timed_out = False
    stderr_tail = ""
    while proc.poll() is None:
        rss = _process_rss_mb(proc.pid)
        if rss is not None:
            peak_mb = max(peak_mb, rss)
        if rss is not None and rss > memory_guard_gb * 1024.0:
            guard_killed = True
            proc.kill()
            break
        if time.perf_counter() - started > timeout_s:
            timed_out = True
            proc.kill()
            break
        time.sleep(0.05)
    try:
        _, stderr = proc.communicate(timeout=10)
        stderr_tail = (stderr or b"").decode("utf-8", errors="replace")[-400:]
    except Exception:  # noqa: BLE001
        pass
    child_payload: dict[str, Any] = {}
    if out_path.exists():
        try:
            child_payload = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            child_payload = {}
    runs = list(child_payload.get("runs") or [])
    expected = int(EXECUTION["keygens"])
    ok_runs = [r for r in runs if r.get("status") == "ok"]
    if guard_killed:
        status, error = "failed", f"memory guard exceeded ({memory_guard_gb} GB)"
    elif timed_out:
        status, error = "failed", f"execution timeout after {timeout_s} s"
    elif proc.returncode not in (0, None) and not runs:
        status, error = "failed", f"child exited {proc.returncode}: {stderr_tail}"
    elif len(ok_runs) == expected:
        status, error = "ok", None
    elif ok_runs:
        status, error = "partial", f"{len(ok_runs)}/{expected} keygens completed"
    else:
        status, error = "failed", (runs[0].get("error") if runs else stderr_tail or "no runs")
    return {
        "status": status,
        "error": error,
        "child_returncode": proc.returncode,
        "memory_guard_gb": memory_guard_gb,
        "guard_killed": guard_killed,
        "observed_peak_rss_mb": round(peak_mb, 1),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "runs": runs,
    }


def _summarise_execution(execution: dict[str, Any], task: str, probe: dict[str, Any]) -> None:
    """Aggregate per-row latencies and simulate-vs-execute divergence in place."""
    runs = [r for r in execution.get("runs", []) if r.get("status") == "ok"]
    if not runs:
        execution["summary"] = {"n_keygens_ok": 0}
        return
    enc = [row["encrypt_s"] for run in runs for row in run["rows"]]
    evl = [row["evaluate_s"] for run in runs for row in run["rows"]]
    dec = [row["decrypt_s"] for run in runs for row in run["rows"]]
    cts = [row["ciphertext_bytes"] for run in runs for row in run["rows"]]
    latency = {
        "encrypt_ms": 1000.0 * float(statistics.mean(enc)),
        "evaluate_ms": 1000.0 * float(statistics.mean(evl)),
        "decrypt_ms": 1000.0 * float(statistics.mean(dec)),
        "roundtrip_ms": 1000.0
        * float(statistics.mean([e + v + d for e, v, d in zip(enc, evl, dec, strict=True)])),
    }
    sim = probe.get("simulate") or {}
    clear = probe.get("clear") or {}
    per_keygen: list[dict[str, Any]] = []
    for run in runs:
        item: dict[str, Any] = {
            "keygen_index": run["keygen_index"],
            "keygen_s": run.get("keygen_s"),
            "evaluation_keys_bytes": run.get("evaluation_keys_bytes"),
            "peak_rss_mb": run.get("peak_rss_mb"),
            "latency_ms_per_row": {
                "encrypt": 1000.0 * float(statistics.mean([r["encrypt_s"] for r in run["rows"]]))
                ,
                "evaluate": 1000.0
                * float(statistics.mean([r["evaluate_s"] for r in run["rows"]])),
                "decrypt": 1000.0
                * float(statistics.mean([r["decrypt_s"] for r in run["rows"]])),
            },
            "ciphertext_bytes_per_row": float(
                statistics.mean([r["ciphertext_bytes"] for r in run["rows"]])
            ),
        }
        outputs = [list(map(float, r["outputs"])) for r in run["rows"]]
        if task == "classification":
            exec_labels = [r.get("label") for r in run["rows"]]
            sim_labels = sim.get("labels")
            clear_labels = clear.get("labels")
            item["execute_labels"] = exec_labels
            if sim_labels is not None and len(sim_labels) == len(exec_labels):
                item["label_agreement_simulate_vs_execute"] = float(
                    np.mean(
                        [
                            int(a == b)
                            for a, b in zip(sim_labels, exec_labels, strict=True)
                        ]
                    )
                )
            if clear_labels is not None and len(clear_labels) == len(exec_labels):
                item["label_agreement_clear_vs_execute"] = float(
                    np.mean(
                        [
                            int(a == b)
                            for a, b in zip(clear_labels, exec_labels, strict=True)
                        ]
                    )
                )
            sim_proba = sim.get("proba")
            if sim_proba is not None:
                try:
                    a = np.asarray(sim_proba, dtype=float)
                    b = np.asarray(outputs, dtype=float)
                    if a.shape == b.shape:
                        item["max_probability_abs_diff"] = float(np.max(np.abs(a - b)))
                except Exception:  # noqa: BLE001
                    pass
        else:
            sim_values = sim.get("values")
            exec_values = [
                float(r["outputs"][0]) if r.get("outputs") else None for r in run["rows"]
            ]
            item["execute_values"] = exec_values
            if sim_values is not None and len(sim_values) == len(exec_values):
                a = np.asarray(sim_values, dtype=float)
                b = np.asarray(exec_values, dtype=float)
                diff = np.abs(a - b)
                item["max_abs_difference"] = float(np.max(diff))
                denom = np.maximum(np.abs(a), 1e-9)
                item["max_relative_difference"] = float(np.max(diff / denom))
        per_keygen.append(item)
    execution["summary"] = {
        "n_keygens_ok": len(runs),
        "keygen_s": [run.get("keygen_s") for run in runs],
        "evaluation_keys_bytes": [run.get("evaluation_keys_bytes") for run in runs],
        "ciphertext_bytes_per_row_mean": float(statistics.mean(cts)),
        "latency_ms_per_row": latency,
        "peak_rss_mb": max(
            [float(run.get("peak_rss_mb") or 0.0) for run in runs]
            + [float(execution.get("observed_peak_rss_mb") or 0.0)]
        ),
        "divergence_per_keygen": per_keygen,
        "simulate_labels": sim.get("labels"),
        "clear_labels": clear.get("labels"),
        "simulate_values": sim.get("values"),
        "clear_values": clear.get("values"),
    }


def _run_execution(
    *,
    pipeline: Any,
    dataset: str,
    arm: str,
    task: str,
    X_exec: np.ndarray,
    classes: list[int] | None,
    workdir: Path,
    probe: dict[str, Any],
) -> dict[str, Any]:
    if pipeline is None:
        return {
            "status": "skipped",
            "error": "no compiled finalist pipeline",
            "summary": {"n_keygens_ok": 0},
            "runs": [],
        }
    try:
        from hesurrogate.bundle.he_bundle import HEModelBundle

        bundle_dir = workdir / f"bundle-{dataset}-{arm}.hebundle"
        bundle = HEModelBundle(pipeline=pipeline, task_name=f"honest-{dataset}-{arm}")
        saved = bundle.save(bundle_dir)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "stage": "bundle",
            "error": _err(exc),
            "summary": {"n_keygens_ok": 0},
            "runs": [],
        }
    exec_workdir = workdir / f"exec-{dataset}-{arm}"
    exec_workdir.mkdir(parents=True, exist_ok=True)
    spec_path = workdir / f"exec-{dataset}-{arm}.spec.json"
    out_path = workdir / f"exec-{dataset}-{arm}.out.json"
    spec = {
        "bundle_path": str(saved),
        "out_path": str(out_path),
        "workdir": str(exec_workdir),
        "X": X_exec.tolist(),
        "classes": classes,
        "task": task,
        "keygens": int(EXECUTION["keygens"]),
        "rows": int(X_exec.shape[0]),
    }
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    execution = _run_child_with_guard(
        spec_path,
        out_path,
        memory_guard_gb=float(EXECUTION["memory_guard_gb"]),
        timeout_s=600.0,
    )
    execution["bundle_dir"] = str(bundle_dir)
    _summarise_execution(execution, task, probe)
    return execution


# -------------------------------------------------------------------- frontier
def _pareto_front(points: list[dict[str, Any]], cost_key: str) -> list[dict[str, Any]]:
    valid = [
        p
        for p in points
        if p.get("score") is not None and p.get(cost_key) is not None
    ]
    front: list[dict[str, Any]] = []
    for candidate in valid:
        dominated = False
        for other in valid:
            if other is candidate:
                continue
            if (
                other["score"] >= candidate["score"]
                and other[cost_key] <= candidate[cost_key]
                and (
                    other["score"] > candidate["score"]
                    or other[cost_key] < candidate[cost_key]
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    front.sort(key=lambda p: (p[cost_key], -p["score"]))
    return front


def _dataset_frontier(result: dict[str, Any]) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    baseline_sweep = (result.get("baseline") or {}).get("sweep") or []
    baseline_selected = (result.get("baseline") or {}).get("selected") or {}
    for row in baseline_sweep:
        if row.get("status") == "ok" and row.get("dev_cv_simulate_score") is not None:
            points.append(
                {
                    "arm": "baseline",
                    "family": baseline_selected.get("family"),
                    "source": "post_hoc_sweep",
                    "trial": None,
                    "n_bits": row.get("n_bits"),
                    "score": row.get("dev_cv_simulate_score"),
                    "latency_ms_proxy": row.get("latency_ms_proxy"),
                    "max_integer_bit_width": row.get("max_integer_bit_width"),
                    "programmable_bootstrap_count": row.get(
                        "programmable_bootstrap_count"
                    ),
                    "serialized_key_material_bytes": row.get(
                        "serialized_key_material_bytes"
                    ),
                }
            )
    fhe_families = (result.get("hesurrogate") or {}).get("families") or {}
    for family, block in fhe_families.items():
        if (block or {}).get("status") != "ok":
            continue
        for trial in block.get("trials") or []:
            if trial.get("penalised") or trial.get("cv_score") is None:
                continue
            points.append(
                {
                    "arm": "hesurrogate",
                    "family": family,
                    "source": "search_trial",
                    "trial": trial.get("trial"),
                    "n_bits": (trial.get("fhe_params") or {}).get("fhe_n_bits"),
                    "score": trial.get("cv_score"),
                    "latency_ms_proxy": trial.get("latency_ms_proxy"),
                    "max_integer_bit_width": trial.get("max_integer_bit_width"),
                    "programmable_bootstrap_count": trial.get(
                        "programmable_bootstrap_count"
                    ),
                    "serialized_key_material_bytes": trial.get(
                        "serialized_key_material_bytes"
                    ),
                }
            )
    frontier: dict[str, Any] = {}
    for label, cost_key in FRONTIER_PAIRS:
        frontier[label] = {}
        for arm in ("baseline", "hesurrogate"):
            arm_points = [p for p in points if p["arm"] == arm]
            frontier[label][arm] = _pareto_front(arm_points, cost_key)
    return frontier


# ------------------------------------------------------------------ worker
def run_dataset(name: str, workdir: Path) -> dict[str, Any]:
    task = DATASET_TASKS[name]
    seeds = _seed_block(name)
    X, y = load_dataset(name)
    train_idx, test_idx = split_indices(name, y)
    X_dev, y_dev = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    X_exec = X_test[: int(EXECUTION["rows"])]
    y_exec = y_test[: int(EXECUTION["rows"])]
    classes = (
        [int(c) for c in np.unique(y)] if task == "classification" else None
    )
    cv = _cv_splitter(task, seeds["cv"])
    metric = METRICS[task]["primary"]
    families = list(MODEL_FAMILIES[task])
    ckpt_dir = workdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "name": name,
        "task": task,
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "seeds": seeds,
        "primary_metric": metric,
        "execution_rows": int(X_exec.shape[0]),
        "execution_row_indices": [int(i) for i in sorted(test_idx)[: len(X_exec)]],
        "y_exec_true": _jsonify(_flat(y_exec).tolist()),
    }

    # ---- Baseline arm
    baseline_families: dict[str, Any] = {}
    for family in families:
        try:
            baseline_families[family] = _run_plaintext_family_search(
                dataset=name,
                task=task,
                family=family,
                X=X_dev,
                y=y_dev,
                cv=cv,
                metric=metric,
                seeds=seeds,
                ckpt_dir=ckpt_dir,
            )
        except Exception as exc:  # noqa: BLE001
            baseline_families[family] = {
                "family": family,
                "status": "failed",
                "error": _err(exc),
                "trials": [],
                "best_params": None,
                "best_cv_score": None,
            }
    selected_baseline = _pick_best_plaintext(baseline_families, families)
    baseline_block: dict[str, Any] = {
        "arm": "baseline",
        "families": baseline_families,
        "selected": selected_baseline,
        "finalist": None,
        "sweep": [],
        "execution": {"status": "skipped", "error": "no selected baseline candidate"},
    }
    if selected_baseline is not None:
        finalist, pipeline, probe = _evaluate_finalist(
            task=task,
            family=selected_baseline["family"],
            model_params=selected_baseline["params"],
            n_bits=4,
            compile_kwargs={},
            X_dev=X_dev,
            y_dev=y_dev,
            X_test=X_test,
            y_test=y_test,
            X_exec=X_exec,
            seeds=seeds,
            compile_repeats=int(EXECUTION["final_compile_repeats"]),
        )
        baseline_block["finalist"] = finalist
        baseline_block["execution"] = _run_execution(
            pipeline=pipeline,
            dataset=name,
            arm="baseline",
            task=task,
            X_exec=X_exec,
            classes=classes,
            workdir=workdir,
            probe=probe,
        )
        sweep: list[dict[str, Any]] = []
        for n_bits in SWEEP_N_BITS:
            sweep.append(
                _evaluate_sweep_point(
                    task=task,
                    family=selected_baseline["family"],
                    model_params=selected_baseline["params"],
                    n_bits=int(n_bits),
                    X_dev=X_dev,
                    y_dev=y_dev,
                    cv=cv,
                    metric=metric,
                    seeds=seeds,
                )
            )
        baseline_block["sweep"] = sweep
    result["baseline"] = baseline_block

    # ---- HESurrogate arm
    fhe_families: dict[str, Any] = {}
    for family in families:
        try:
            fhe_families[family] = _run_fhe_family_search(
                dataset=name,
                task=task,
                family=family,
                X=X_dev,
                y=y_dev,
                cv=cv,
                metric=metric,
                seeds=seeds,
                ckpt_dir=ckpt_dir,
            )
        except Exception as exc:  # noqa: BLE001
            fhe_families[family] = {
                "family": family,
                "status": "failed",
                "error": _err(exc),
                "trials": [],
                "best": None,
                "best_cv_score": None,
                "counts": {"n_trials": 0, "penalised": 0, "failed": 0, "invalid": 0},
            }
    selected_fhe = _pick_best_hesurrogate(fhe_families, families)
    fhe_block: dict[str, Any] = {
        "arm": "hesurrogate",
        "families": fhe_families,
        "selected": selected_fhe,
        "finalist": None,
        "execution": {"status": "skipped", "error": "no admissible HESurrogate candidate"},
    }
    if selected_fhe is not None:
        from hesurrogate.core.search_space import FHEParameterSpace, compile_kwargs

        space = FHEParameterSpace(
            n_bits=(2, 8),
            error_rate=(1e-4, 1e-1),
            error_modes=("p_error",),
            rounding_bits=(None,),
            comparison_budget=32,
        )
        fhe_params = selected_fhe["fhe_params"]
        n_bits = int(fhe_params.get("fhe_n_bits", 4))
        kwargs = compile_kwargs(fhe_params, space)
        finalist, pipeline, probe = _evaluate_finalist(
            task=task,
            family=selected_fhe["family"],
            model_params=selected_fhe["model_params"],
            n_bits=n_bits,
            compile_kwargs=kwargs,
            X_dev=X_dev,
            y_dev=y_dev,
            X_test=X_test,
            y_test=y_test,
            X_exec=X_exec,
            seeds=seeds,
            compile_repeats=int(ARMS["hesurrogate"]["final"]["compile_repeats"]),
        )
        fhe_block["finalist"] = finalist
        fhe_block["execution"] = _run_execution(
            pipeline=pipeline,
            dataset=name,
            arm="hesurrogate",
            task=task,
            X_exec=X_exec,
            classes=classes,
            workdir=workdir,
            probe=probe,
        )
    result["hesurrogate"] = fhe_block
    result["frontier"] = _dataset_frontier(result)
    return result


# -------------------------------------------------------------------- summary
def _bootstrap_ci(values: list[float], seed: int) -> list[float] | None:
    if not values:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    draws = rng.integers(
        0, len(arr), size=(int(STATISTICS["bootstrap"]["resamples"]), len(arr))
    )
    means = arr[draws].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _summarise(summary_input: list[dict[str, Any]]) -> dict[str, Any]:
    paired: list[dict[str, Any]] = []
    for dataset in summary_input:
        task = dataset["task"]
        metric = METRICS[task]["primary"]
        base_fin = (dataset.get("baseline") or {}).get("finalist") or {}
        fhe_fin = (dataset.get("hesurrogate") or {}).get("finalist") or {}
        base_primary = None
        fhe_primary = None
        if base_fin.get("status") == "ok":
            base_primary = (base_fin.get("primary") or {}).get("simulate")
        if fhe_fin.get("status") == "ok":
            fhe_primary = (fhe_fin.get("primary") or {}).get("simulate")
        delta = None
        outcome = "scored"
        if base_primary is None or fhe_primary is None:
            outcome = "failed"
            if base_primary is None and fhe_primary is None:
                outcome = "both_failed"
            elif base_primary is None:
                outcome = "baseline_failed"
            else:
                outcome = "hesurrogate_failed"
        else:
            delta = float(fhe_primary) - float(base_primary)
        paired.append(
            {
                "dataset": dataset["name"],
                "task": task,
                "metric": metric,
                "baseline": base_primary,
                "hesurrogate": fhe_primary,
                "delta": delta,
                "outcome": outcome,
                "baseline_family": (dataset.get("baseline") or {}).get("selected", {}).get(
                    "family"
                )
                if (dataset.get("baseline") or {}).get("selected")
                else None,
                "hesurrogate_family": (dataset.get("hesurrogate") or {}).get("selected", {}).get(
                    "family"
                )
                if (dataset.get("hesurrogate") or {}).get("selected")
                else None,
            }
        )
    scored = [row for row in paired if row["delta"] is not None]
    deltas = [float(row["delta"]) for row in scored]
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    pooled = {
        "n_datasets": len(paired),
        "n_scored": len(scored),
        "n_failures": len(paired) - len(scored),
        "mean_delta": float(np.mean(deltas)) if deltas else None,
        "median_delta": float(np.median(deltas)) if deltas else None,
        "win_tie_loss": {"wins": wins, "ties": ties, "losses": losses},
        "bootstrap_ci95": _bootstrap_ci(deltas, int(STATISTICS["bootstrap"]["seed"])),
        "by_task": {},
    }
    for task in ("classification", "regression"):
        task_rows = [row for row in scored if row["task"] == task]
        task_deltas = [float(row["delta"]) for row in task_rows]
        pooled["by_task"][task] = {
            "n": len(task_rows),
            "mean_delta": float(np.mean(task_deltas)) if task_deltas else None,
            "median_delta": float(np.median(task_deltas)) if task_deltas else None,
        }
    pooled["decision_rule"] = (
        "H1 superiority reported only if the bootstrap 95% CI for the mean paired delta "
        "lies strictly above 0; otherwise no evidence of superiority"
    )
    ci = pooled["bootstrap_ci95"]
    pooled["h1_superiority"] = bool(
        ci is not None and ci[0] is not None and ci[0] > 0 and pooled["n_failures"] == 0
    )
    # divergence summary
    divergence: dict[str, Any] = {"classification": [], "regression": []}
    for dataset in summary_input:
        task = dataset["task"]
        for arm in ("baseline", "hesurrogate"):
            execution = (dataset.get(arm) or {}).get("execution") or {}
            summary = execution.get("summary") or {}
            for item in summary.get("divergence_per_keygen") or []:
                divergence[task].append(
                    {
                        "dataset": dataset["name"],
                        "arm": arm,
                        "keygen_index": item.get("keygen_index"),
                        **{
                            key: value
                            for key, value in item.items()
                            if key
                            in {
                                "label_agreement_simulate_vs_execute",
                                "label_agreement_clear_vs_execute",
                                "max_probability_abs_diff",
                                "max_abs_difference",
                                "max_relative_difference",
                            }
                        },
                    }
                )
    failures: list[dict[str, Any]] = []
    for dataset in summary_input:
        for arm in ("baseline", "hesurrogate"):
            block = dataset.get(arm) or {}
            finalist = block.get("finalist") or {}
            if finalist and finalist.get("status") != "ok":
                failures.append(
                    {
                        "dataset": dataset["name"],
                        "arm": arm,
                        "stage": "finalist",
                        "error": finalist.get("error"),
                    }
                )
            execution = block.get("execution") or {}
            if execution and execution.get("status") not in {"ok", None}:
                failures.append(
                    {
                        "dataset": dataset["name"],
                        "arm": arm,
                        "stage": "execution",
                        "error": execution.get("error") or execution.get("status"),
                    }
                )
            for family, search_block in (block.get("families") or {}).items():
                if (search_block or {}).get("status") == "failed":
                    failures.append(
                        {
                            "dataset": dataset["name"],
                            "arm": arm,
                            "stage": f"search:{family}",
                            "error": (search_block or {}).get("error"),
                        }
                    )
    return {
        "paired": paired,
        "pooled": pooled,
        "divergence": divergence,
        "failures": failures,
    }


# -------------------------------------------------------------------- reports
def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _bytes_fmt(value: Any) -> str:
    if value is None:
        return "—"
    val = float(value)
    if val >= 1024 * 1024:
        return f"{val / (1024 * 1024):.1f} MiB"
    if val >= 1024:
        return f"{val / 1024:.1f} KiB"
    return f"{val:.0f} B"


def _finalist_row(dataset: dict[str, Any], arm: str) -> dict[str, Any]:
    block = dataset.get(arm) or {}
    finalist = block.get("finalist") or {}
    execution = block.get("execution") or {}
    summary = execution.get("summary") or {}
    latency = summary.get("latency_ms_per_row") or {}
    primary = finalist.get("primary") or {}
    metrics = finalist.get("metrics") or {}
    simulate = metrics.get("simulate") or {}
    repeat0 = simulate.get("repeat_0") or {}
    profile0 = (finalist.get("profiles") or {}).get("repeat_0") or {}
    return {
        "dataset": dataset["name"],
        "task": dataset["task"],
        "arm": arm,
        "status": finalist.get("status", "missing"),
        "family": finalist.get("family"),
        "selected_family": (block.get("selected") or {}).get("family"),
        "n_bits": finalist.get("n_bits"),
        "primary_float": primary.get("float"),
        "primary_clear": primary.get("clear"),
        "primary_simulate": primary.get("simulate"),
        "primary_simulate_repeat1": primary.get("simulate_repeat_1"),
        "accuracy_simulate": repeat0.get("accuracy"),
        "mae_simulate": repeat0.get("mae"),
        "max_bit_width": profile0.get("max_integer_bit_width"),
        "pbs": profile0.get("programmable_bootstrap_count"),
        "key_material_bytes": (
            None
            if profile0.get("size_of_bootstrap_keys_bytes") is None
            or profile0.get("size_of_keyswitch_keys_bytes") is None
            else int(profile0.get("size_of_bootstrap_keys_bytes"))
            + int(profile0.get("size_of_keyswitch_keys_bytes"))
        ),
        "compile_s": (finalist.get("compile_seconds") or {}).get("repeat_0"),
        "keygen_s": (summary.get("keygen_s") or [None])[0],
        "evaluation_keys_bytes": (summary.get("evaluation_keys_bytes") or [None])[0],
        "ciphertext_bytes_per_row": summary.get("ciphertext_bytes_per_row_mean"),
        "encrypt_ms": latency.get("encrypt_ms"),
        "evaluate_ms": latency.get("evaluate_ms"),
        "decrypt_ms": latency.get("decrypt_ms"),
        "roundtrip_ms": latency.get("roundtrip_ms"),
        "execution_status": execution.get("status"),
        "execution_error": execution.get("error"),
        "divergence": (summary.get("divergence_per_keygen") or [None])[0],
    }


def _frontier_summary_row(dataset: dict[str, Any]) -> dict[str, Any]:
    frontier = dataset.get("frontier") or {}
    out = {"dataset": dataset["name"], "task": dataset["task"], "pairs": {}}
    for label, _cost in FRONTIER_PAIRS:
        entry = frontier.get(label) or {}
        out["pairs"][label] = {
            arm: len(entry.get(arm) or []) for arm in ("baseline", "hesurrogate")
        }
    return out


def _negative_findings(summary: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    paired_by_dataset = {row["dataset"]: row for row in summary["paired"]}
    for row in summary["paired"]:
        if row["delta"] is not None and row["delta"] < 0:
            findings.append(
                "Baseline beat HESurrogate on "
                f"`{row['dataset']}` (delta {row['delta']:+.4f} {row['metric']}; "
                f"baseline={row['baseline_family']}, HESurrogate={row['hesurrogate_family']})."
            )
        elif row["delta"] is None:
            findings.append(
                f"Primary endpoint missing on `{row['dataset']}` ({row['outcome']})."
            )
    linear_by_arm: dict[str, list[str]] = {"baseline": [], "hesurrogate": []}
    budget = int(ARMS["hesurrogate"]["budget"]["max_bootstrap_count"])
    for dataset in summary.get("datasets_raw", []):
        for arm in ("baseline", "hesurrogate"):
            block = dataset.get(arm) or {}
            family = (block.get("selected") or {}).get("family")
            if family and family in {"LogisticRegression", "Ridge"}:
                linear_by_arm[arm].append(f"`{dataset['name']}` ({family})")
            if arm == "baseline":
                profile = (
                    ((block.get("finalist") or {}).get("profiles") or {}).get("repeat_0") or {}
                )
                pbs = profile.get("programmable_bootstrap_count")
                row = paired_by_dataset.get(dataset["name"], {})
                delta = row.get("delta")
                if pbs is not None and pbs > budget and delta is not None and delta < 0:
                    findings.append(
                        f"Baseline finalist on `{dataset['name']}` used {pbs} PBS "
                        f"(above the HESurrogate search budget of {budget}) and beat "
                        f"HESurrogate (delta {delta:+.4f})."
                    )
    for arm, items in linear_by_arm.items():
        if items:
            findings.append(
                f"Simple linear family selected by the {arm} arm on: " + ", ".join(items) + "."
            )
    for dataset in summary.get("datasets_raw", []):
        for arm in ("baseline", "hesurrogate"):
            finalist = (dataset.get(arm) or {}).get("finalist") or {}
            primary = finalist.get("primary") or {}
            first = primary.get("simulate")
            second = primary.get("simulate_repeat_1")
            if (
                first is not None
                and second is not None
                and round(first, 4) != round(second, 4)
            ):
                findings.append(
                    f"Compile-time simulation dispersion on `{dataset['name']}` ({arm}): "
                    f"repeat_0={first:.4f}, repeat_1={second:.4f}."
                )
    for failure in summary.get("failures", []):
        findings.append(
            f"Failure — `{failure['dataset']}` / {failure['arm']} / {failure['stage']}: "
            f"{failure['error']}"
        )
    for task in ("classification", "regression"):
        for item in summary.get("divergence", {}).get(task, []):
            if task == "classification":
                agreement = item.get("label_agreement_simulate_vs_execute")
                if agreement is not None and agreement < 1.0:
                    findings.append(
                        "Simulation-vs-execution label disagreement on "
                        f"`{item['dataset']}` ({item['arm']}, keygen {item['keygen_index']}): "
                        f"agreement {agreement:.3f}."
                    )
            else:
                diff = item.get("max_abs_difference")
                if diff is not None and diff > 0:
                    findings.append(
                        "Simulation-vs-execution regression divergence on "
                        f"`{item['dataset']}` ({item['arm']}, keygen {item['keygen_index']}): "
                        f"max abs diff {diff:.4f}."
                    )
    if not findings:
        findings.append("No negative findings beyond the caveats in DESIGN.md.")
    return findings


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(":---" for _ in header) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_report(payload: dict[str, Any], *, nav: bool) -> str:
    """Render the measured benchmark as Markdown (repo report or docs page)."""
    summary = payload["summary"]
    pooled = summary["pooled"]
    datasets = payload["datasets"]
    lines: list[str] = []
    if nav:
        lines.append("(benchmark-protocol)=\n\n")
    lines.append("# The Honest FHE Benchmark — measured results\n")
    lines.append(
        f"Protocol v{payload['protocol']['version']} "
        f"(`protocol_sha256` `{payload['protocol']['sha256']}`), measured "
        f"{payload['run']['date']} on `{payload['host']['platform']}` with "
        f"`{payload['host']['python']}`. Pinned stack: "
        f"concrete-ml {ENVIRONMENT_PINS['concrete-ml']}, "
        f"concrete-python {ENVIRONMENT_PINS['concrete-python']}, "
        f"numpy {ENVIRONMENT_PINS['numpy']}, "
        f"scikit-learn {ENVIRONMENT_PINS['scikit-learn']}, "
        f"pandas {ENVIRONMENT_PINS['pandas']}, "
        f"xgboost {ENVIRONMENT_PINS['xgboost']}, "
        f"torch {ENVIRONMENT_PINS['torch']}, "
        f"SKSurrogate {ENVIRONMENT_PINS['SKSurrogate']}. "
        "Every number names the mode that produced it: `float` (unquantised reference), "
        "`clear` (quantised graph, FHE disabled), `simulate` (`fhe=\"simulate\"` "
        "compiled-circuit replay) or `execute` (encrypted client/server round trip).\n"
    )
    archive = payload.get("archive") or {}
    archive_line = ""
    if archive.get("doi"):
        archive_line = (
            f" Archived on Zenodo: DOI [`{archive['doi']}`]"
            f"({archive.get('doi_url') or 'https://doi.org/' + archive['doi']}) "
            f"(record {archive.get('record_id')}, version {archive.get('version')}, "
            f"source commit `{str(archive.get('source_commit') or '')[:7]}`)."
        )
    if nav:
        lines.append(
            "Protocol pre-registration: "
            "[`benchmarks/DESIGN.md`]"
            "(https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/DESIGN.md)."
            + (
                archive_line + " "
                if archive_line
                else " A citable Zenodo DOI accompanies the archived release artifacts. "
            )
            + "Raw measurements are in "
            "[`benchmarks/honest_benchmark.json`]"
            "(https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/honest_benchmark.json).\n"
        )
    else:
        lines.append(
            "Machine-readable snapshot: `benchmarks/honest_benchmark.json` "
            "(regenerated by `python benchmarks/honest_benchmark.py --run`)."
            + archive_line
            + "\n"
        )
    lines.append("## Headline (primary endpoint)\n")
    lines.append(
        "Primary endpoint: sealed-test `balanced_accuracy` (classification) / "
        "`R²` (regression) of each arm's finalist in **`fhe=\"simulate\"`** mode "
        "(first of the two pre-registered compiles). Paired difference Δ = HESurrogate − "
        "Baseline on identical splits.\n"
    )
    rows = []
    for row in summary["paired"]:
        rows.append(
            [
                row["dataset"],
                row["task"],
                _fmt(row["baseline"]),
                _fmt(row["hesurrogate"]),
                "—" if row["delta"] is None else f"{row['delta']:+.4f}",
                row["outcome"],
                str(row["baseline_family"] or "—"),
                str(row["hesurrogate_family"] or "—"),
            ]
        )
    lines.append(
        _table(
            ["dataset", "task", "Baseline", "HESurrogate", "Δ", "outcome", "baseline family",
             "HESurrogate family"],
            rows,
        )
    )
    ci = pooled["bootstrap_ci95"]
    wtl = pooled["win_tie_loss"]
    h1_text = "superiority supported" if pooled["h1_superiority"] else "no evidence of superiority"
    lines.append(
        f"\nPooled over {pooled['n_scored']}/{pooled['n_datasets']} scored datasets: "
        f"mean Δ **{_fmt(pooled['mean_delta'])}**, median Δ "
        f"**{_fmt(pooled['median_delta'])}**, W/T/L "
        f"**{wtl['wins']}/{wtl['ties']}/{wtl['losses']}**, bootstrap 95% CI "
        f"**[{_fmt(ci[0]) if ci else '—'}, {_fmt(ci[1]) if ci else '—'}]** "
        f"(10,000 resamples, seed {STATISTICS['bootstrap']['seed']}). "
        f"Failures: **{pooled['n_failures']}**. Decision rule (pre-registered): "
        "superiority is reported only if the CI lies strictly above 0; "
        f"**H1 conclusion: {h1_text}**."
    )
    task_bits = []
    for task, block in pooled["by_task"].items():
        task_bits.append(
            f"{task} (n={block['n']}): mean Δ {_fmt(block['mean_delta'])}, "
            f"median Δ {_fmt(block['median_delta'])}"
        )
    lines.append("By task — " + "; ".join(task_bits) + ".\n")

    lines.append("## Finalist table (held-out test + circuit cost + encrypted round trip)\n")
    rows = []
    for dataset in datasets:
        for arm in ("baseline", "hesurrogate"):
            item = _finalist_row(dataset, arm)
            rows.append(
                [
                    item["dataset"],
                    item["task"],
                    arm,
                    item["status"],
                    str(item["family"] or "—"),
                    _fmt(item["n_bits"], 0),
                    _fmt(item["primary_float"]),
                    _fmt(item["primary_clear"]),
                    _fmt(item["primary_simulate"]),
                    _fmt(item["primary_simulate_repeat1"]),
                    _fmt(item["max_bit_width"], 0),
                    _fmt(item["pbs"], 0),
                    _bytes_fmt(item["key_material_bytes"]),
                    _fmt(item["compile_s"], 3),
                    _fmt(item["keygen_s"], 3),
                    _bytes_fmt(item["evaluation_keys_bytes"]),
                    _bytes_fmt(item["ciphertext_bytes_per_row"]),
                    _fmt(item["evaluate_ms"], 2),
                    _fmt(item["roundtrip_ms"], 2),
                    item["execution_status"] or "—",
                ]
            )
    lines.append(
        _table(
            [
                "dataset",
                "task",
                "arm",
                "finalist",
                "family",
                "n_bits",
                "float",
                "clear",
                "sim (r0)",
                "sim (r1)",
                "bit width",
                "PBS",
                "key material",
                "compile s",
                "keygen s",
                "eval-key bytes",
                "ct bytes/row",
                "exec eval ms",
                "exec round trip ms",
                "encrypted",
            ],
            rows,
        )
    )
    lines.append(
        "\n`exec eval ms` is measured `fhe=\"execute\"` server evaluation per row "
        "(`X-FHE-Execution` analogue); `exec round trip ms` adds client encrypt + "
        "decrypt. `key material` is the theoretical `circuit.statistics` sum "
        "(bootstrap + keyswitch keys), not a keygen measurement; `eval-key bytes` is the "
        "measured serialized evaluation key from the first keygen. PBS and bit width come "
        "from the compiled `Circuit`. The two `sim` columns are the two independent "
        "finalist compiles (compile-time dispersion). `—` means not measured or failed.\n"
    )

    lines.append("## Simulation-to-execution divergence\n")
    lines.append(
        "Measured on `sorted(test_idx)[:5]` rows with two independent keygens per finalist; "
        "comparisons are against the same finalist's `fhe=\"simulate\"` outputs. Label "
        "agreement is a fraction of the 5 rows; probability/regression differences are max "
        "absolute gaps; regression relative gaps divide by max(|simulate|, 1e-9).\n"
    )
    div_rows = []
    for task in ("classification", "regression"):
        for item in summary["divergence"].get(task, []):
            if task == "classification":
                div_rows.append(
                    [
                        item["dataset"],
                        item["arm"],
                        str(item["keygen_index"]),
                        _fmt(item.get("label_agreement_simulate_vs_execute"), 3),
                        _fmt(item.get("label_agreement_clear_vs_execute"), 3),
                        _fmt(item.get("max_probability_abs_diff"), 6),
                        "—",
                        "—",
                    ]
                )
            else:
                div_rows.append(
                    [
                        item["dataset"],
                        item["arm"],
                        str(item["keygen_index"]),
                        "—",
                        "—",
                        "—",
                        _fmt(item.get("max_abs_difference"), 6),
                        _fmt(item.get("max_relative_difference"), 6),
                    ]
                )
    lines.append(
        _table(
            [
                "dataset",
                "arm",
                "keygen",
                "sim↔exec label agreement",
                "clear↔exec label agreement",
                "max prob abs Δ",
                "max abs Δ (reg)",
                "max rel Δ (reg)",
            ],
            div_rows,
        )
    )

    lines.append("\n## Pareto frontier (development-CV score vs circuit cost)\n")
    lines.append(
        "Non-dominated point counts per dataset (pairs defined in `DESIGN.md` §7; "
        "scores are development-CV values recorded during search, sealed test is not used). "
        "The full point lists are in `honest_benchmark.json` under each dataset's "
        "`frontier`.\n"
    )
    f_rows = []
    for dataset in datasets:
        entry = _frontier_summary_row(dataset)
        for label, counts in entry["pairs"].items():
            f_rows.append(
                [
                    dataset["name"],
                    label,
                    str(counts["baseline"]),
                    str(counts["hesurrogate"]),
                ]
            )
    lines.append(
        _table(
            ["dataset", "objective pair", "baseline front pts", "HESurrogate front pts"],
            f_rows,
        )
    )
    lines.append(
        "\nLatency in the frontier is `latency_ms_proxy` (simulated `fhe=\"simulate\"` "
        "wall clock per row), never encrypted latency; key material is the theoretical "
        "`circuit.statistics` sum. Baseline points come from the pre-registered post-hoc "
        "`n_bits ∈ {2,3,4,5,6,8}` sweep over its selected plaintext pipeline; HESurrogate "
        "points are its deployed search trials (max bit width/PBS/key material across "
        "folds, mean latency proxy).\n"
    )

    lines.append("## Negative results and failure modes\n")
    for finding in _negative_findings({**summary, "datasets_raw": datasets}):
        lines.append(f"- {finding}")
    lines.append("")

    lines.append("## Interpretation rules and limitations\n")
    lines.append(
        "- **Simulation is not encryption.** The primary endpoint is `fhe=\"simulate\"` "
        "for both arms; encrypted execution is reported separately on 5 rows and 2 keygens.\n"
        "- **HESurrogate is budget-constrained.** Its finalists satisfy "
        f"`max_bit_width={ARMS['hesurrogate']['budget']['max_bit_width']}` and "
        f"`max_bootstrap_count={ARMS['hesurrogate']['budget']['max_bootstrap_count']}`; "
        "the baseline post-hoc compile has no circuit budget, so the baseline may select "
        "circuits the HESurrogate arm would reject.\n"
        "- **Compile-time nondeterminism.** Each finalist was compiled twice; the two "
        "`sim` columns above show the dispersion. Search candidates were compiled once per "
        "fold by the frozen protocol.\n"
        "- **Small n.** 8 datasets (4 classification, 4 regression); the pooled CI is "
        "descriptive and no significance claim is made.\n"
        "- **Hyperparameter budget.** 20 trials per dataset per arm (5 per model family) "
        "× 3 folds; 4 model families per task; see `DESIGN.md` §5.\n"
        "- **Failures are results.** Any compile, bundle or execution failure is recorded "
        "above and in the JSON, never dropped.\n"
    )
    if nav:
        if archive.get("doi"):
            lines.append(
                "- **Archive.** Raw results, scripts and environment manifests are archived "
                f"on Zenodo with DOI [`{archive['doi']}`]"
                f"({archive.get('doi_url') or 'https://doi.org/' + archive['doi']}).\n"
            )
        else:
            lines.append(
                "- **Archive.** Raw results, scripts and environment manifests accompany the "
                "archived release artifacts with a citable Zenodo DOI.\n"
            )
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------- runner
def _split_from_protocol() -> list[int]:
    return [dataset_index(name) for name in DATASET_NAMES]


def _launch_dataset_worker(
    name: str, result_path: Path, workdir: Path
) -> subprocess.Popen:
    script = str(Path(__file__).resolve())
    return subprocess.Popen(
        [
            sys.executable,
            script,
            "--dataset-worker",
            name,
            "--result",
            str(result_path),
            "--workdir",
            str(workdir),
        ],
        stdout=open(result_path.with_suffix(".stdout.log"), "w", encoding="utf-8"),
        stderr=open(result_path.with_suffix(".stderr.log"), "w", encoding="utf-8"),
    )


def run_benchmark(*, workers: int | None = None, run_dir: str | None = None) -> int:
    """Run the frozen protocol across all 8 datasets and write the artifacts."""
    report = verify_protocol(check_pins=True)
    if not report["ok"]:
        print(json.dumps(report, indent=2), file=sys.stderr)
        raise SystemExit("protocol check failed; refusing to measure")
    started = time.perf_counter()
    run_root = Path(run_dir) if run_dir else Path(tempfile.mkdtemp(prefix="honest-bench-"))
    run_root.mkdir(parents=True, exist_ok=True)
    if workers is None:
        workers = min(len(DATASET_NAMES), max(1, (os.cpu_count() or 1) // 4))
    workers = max(1, min(workers, len(DATASET_NAMES)))
    pending = list(DATASET_NAMES)
    running: dict[str, tuple[subprocess.Popen, Path]] = {}
    completed: dict[str, dict[str, Any]] = {}
    failed: dict[str, str] = {}
    print(f"honest benchmark: {workers} workers, run dir {run_root}", flush=True)
    while pending or running:
        while pending and len(running) < workers:
            name = pending.pop(0)
            result_path = run_root / f"dataset-{name}.json"
            workdir = run_root / name
            workdir.mkdir(parents=True, exist_ok=True)
            proc = _launch_dataset_worker(name, result_path, workdir)
            running[name] = (proc, result_path)
            print(f"· started {name}", flush=True)
        finished_names = []
        for name, (proc, _result_path) in running.items():
            if proc.poll() is not None:
                finished_names.append(name)
        for name in finished_names:
            proc, result_path = running.pop(name)
            if result_path.exists():
                try:
                    completed[name] = json.loads(result_path.read_text(encoding="utf-8"))
                    print(f"✓ finished {name}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failed[name] = f"unreadable result: {exc}"
                    print(f"✗ {name}: {failed[name]}", flush=True)
            else:
                log_tail = ""
                err_path = result_path.with_suffix(".stderr.log")
                if err_path.exists():
                    log_tail = err_path.read_text(encoding="utf-8", errors="replace")[-400:]
                failed[name] = f"worker exited {proc.returncode}: {log_tail}"
                print(f"✗ {name}: {failed[name]}", flush=True)
        if running and not finished_names:
            time.sleep(1.0)
    datasets: list[dict[str, Any]] = []
    for name in DATASET_NAMES:
        if name in completed:
            datasets.append(completed[name])
        else:
            datasets.append(
                {
                    "name": name,
                    "task": DATASET_TASKS[name],
                    "status": "failed",
                    "error": failed.get(name, "worker produced no result"),
                    "baseline": {"status": "failed", "error": failed.get(name)},
                    "hesurrogate": {"status": "failed", "error": failed.get(name)},
                    "frontier": {},
                }
            )
    summary = _summarise(datasets)
    doc = protocol_document()
    payload: dict[str, Any] = {
        "protocol": {
            "name": doc["protocol"]["name"],
            "version": doc["protocol"]["version"],
            "frozen": doc["protocol"]["frozen"],
            "sha256": doc["protocol_sha256"],
        },
        "run": {
            "date": time.strftime("%Y-%m-%d", time.gmtime()),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_seconds": round(time.perf_counter() - started, 1),
            "workers": workers,
            "failed_datasets": failed,
        },
        "host": {
            "platform": f"{platform.system()}/{platform.machine()}",
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "config": {
            "protocol_version": PROTOCOL_VERSION,
            "test_fraction": TEST_FRACTION,
            "cv_folds": CV_FOLDS,
            "search_trials_per_arm": ARMS["baseline"]["search"]["trials"],
            "trials_per_family": ARMS["baseline"]["search"]["trials_per_family"],
            "sweep_n_bits": SWEEP_N_BITS,
        },
        "datasets": datasets,
        "summary": summary,
    }
    payload = _jsonify(payload)
    json_path = HERE / "honest_benchmark.json"
    md_path = HERE / "honest_benchmark.md"
    docs_path = REPO_ROOT / "docs" / "guides" / "honest-benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_report(payload, nav=False), encoding="utf-8")
    if docs_path.parent.exists():
        docs_path.write_text(render_report(payload, nav=True), encoding="utf-8")
    print(f"wrote {json_path}, {md_path}, {docs_path}", flush=True)
    print(
        f"primary: mean delta {summary['pooled']['mean_delta']}, "
        f"W/T/L {summary['pooled']['win_tie_loss']}, "
        f"failures {summary['pooled']['n_failures']}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="honest_benchmark_run.py")
    parser.add_argument("--dataset-worker", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--workdir", help=argparse.SUPPRESS)
    parser.add_argument("--execution-child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execution_child:
        return _execution_child(args.execution_child)
    if args.dataset_worker:
        result = run_dataset(args.dataset_worker, Path(args.workdir))
        Path(args.result).write_text(
            json.dumps(_jsonify(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return 0
    parser.error("run this module through benchmarks/honest_benchmark.py --run")
    return 2


if __name__ == "__main__":
    sys.exit(main())
