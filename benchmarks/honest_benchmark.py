"""G2.1 pre-registered protocol for the HESurrogate Honest FHE Benchmark.

Single CLI entry point for the frozen protocol (human-readable spec:
``benchmarks/DESIGN.md``)::

    env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --protocol
    env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --check

``--protocol`` prints the canonical JSON protocol document together with
``protocol_sha256`` (the SHA-256 of the sorted, compact JSON of ``protocol``).
``--check`` loads all 8 datasets, recomputes the dataset and split fingerprints and
verifies the installed package pins; it exits non-zero on any mismatch.

The protocol is frozen before any benchmark measurement (G2.2): edits must be
recorded as dated entries in the ``Deviations`` section of ``DESIGN.md`` and the
pinned fingerprints below updated together with the document.

This module imports only the standard library, NumPy and scikit-learn dataset
helpers; it never imports ``concrete`` or ``torch``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
    make_classification,
    make_friedman1,
    make_friedman2,
    make_regression,
)
from sklearn.model_selection import train_test_split

__all__ = [
    "PROTOCOL_VERSION",
    "build_protocol",
    "protocol_document",
    "verify_protocol",
    "main",
]

PROTOCOL_VERSION = "1.0.1"
FROZEN_DATE = "2026-12-26"
MASTER_SEED = 20260101
TEST_FRACTION = 0.30
CV_FOLDS = 3
SEARCH_TRIALS = 20
MIN_EVAL_TRIALS = 5

#: Frozen dataset order (index drives the per-dataset seeds).
DATASET_NAMES: tuple[str, ...] = (
    "breast_cancer",
    "wine",
    "iris",
    "synthetic_binary",
    "diabetes",
    "friedman1",
    "friedman2",
    "synthetic_linear",
)

DATASET_TASKS: dict[str, str] = {
    "breast_cancer": "classification",
    "wine": "classification",
    "iris": "classification",
    "synthetic_binary": "classification",
    "diabetes": "regression",
    "friedman1": "regression",
    "friedman2": "regression",
    "synthetic_linear": "regression",
}

DATASET_SOURCES: dict[str, dict[str, Any]] = {
    "breast_cancer": {
        "loader": "sklearn.datasets.load_breast_cancer",
        "kwargs": {},
        "origin": "UCI breast cancer Wisconsin (offline, scikit-learn built-in)",
    },
    "wine": {
        "loader": "sklearn.datasets.load_wine",
        "kwargs": {},
        "origin": "UCI wine (offline, scikit-learn built-in)",
    },
    "iris": {
        "loader": "sklearn.datasets.load_iris",
        "kwargs": {},
        "origin": "UCI iris (offline, scikit-learn built-in)",
    },
    "synthetic_binary": {
        "loader": "sklearn.datasets.make_classification",
        "kwargs": {
            "n_samples": 600,
            "n_features": 14,
            "n_informative": 8,
            "n_redundant": 2,
            "n_repeated": 0,
            "n_classes": 2,
            "weights": [0.8, 0.2],
            "flip_y": 0.03,
            "class_sep": 1.3,
            "random_state": MASTER_SEED,
        },
        "origin": "imbalanced synthetic credit-style binary classification",
    },
    "diabetes": {
        "loader": "sklearn.datasets.load_diabetes",
        "kwargs": {},
        "origin": "UCI diabetes (offline, scikit-learn built-in)",
    },
    "friedman1": {
        "loader": "sklearn.datasets.make_friedman1",
        "kwargs": {
            "n_samples": 600,
            "n_features": 10,
            "noise": 1.0,
            "random_state": MASTER_SEED,
        },
        "origin": "Friedman #1 additive nonlinear regression (10 features, noise 1.0)",
    },
    "friedman2": {
        "loader": "sklearn.datasets.make_friedman2",
        "kwargs": {
            "n_samples": 600,
            "noise": 0.0,
            "random_state": MASTER_SEED,
        },
        "origin": "Friedman #2 rational interaction regression (4 features, large target scale)",
    },
    "synthetic_linear": {
        "loader": "sklearn.datasets.make_regression",
        "kwargs": {
            "n_samples": 600,
            "n_features": 8,
            "n_informative": 5,
            "noise": 5.0,
            "random_state": MASTER_SEED,
        },
        "origin": "synthetic dense linear regression with Gaussian noise",
    },
}


def _load_breast_cancer() -> tuple[np.ndarray, np.ndarray]:
    return load_breast_cancer(return_X_y=True)


def _load_wine() -> tuple[np.ndarray, np.ndarray]:
    return load_wine(return_X_y=True)


def _load_iris() -> tuple[np.ndarray, np.ndarray]:
    return load_iris(return_X_y=True)


def _load_synthetic_binary() -> tuple[np.ndarray, np.ndarray]:
    kwargs = DATASET_SOURCES["synthetic_binary"]["kwargs"]
    return make_classification(**kwargs)


def _load_diabetes() -> tuple[np.ndarray, np.ndarray]:
    return load_diabetes(return_X_y=True)


def _load_friedman1() -> tuple[np.ndarray, np.ndarray]:
    return make_friedman1(**DATASET_SOURCES["friedman1"]["kwargs"])


def _load_friedman2() -> tuple[np.ndarray, np.ndarray]:
    return make_friedman2(**DATASET_SOURCES["friedman2"]["kwargs"])


def _load_synthetic_linear() -> tuple[np.ndarray, np.ndarray]:
    return make_regression(**DATASET_SOURCES["synthetic_linear"]["kwargs"])


DATASET_LOADERS: dict[str, Callable[[], tuple[np.ndarray, np.ndarray]]] = {
    "breast_cancer": _load_breast_cancer,
    "wine": _load_wine,
    "iris": _load_iris,
    "synthetic_binary": _load_synthetic_binary,
    "diabetes": _load_diabetes,
    "friedman1": _load_friedman1,
    "friedman2": _load_friedman2,
    "synthetic_linear": _load_synthetic_linear,
}

#: Frozen package pins (requirements-core.txt / requirements.lock.txt, 2026-12-26).
ENVIRONMENT_PINS: dict[str, str] = {
    "python": "3.11.15",
    "concrete-ml": "1.9.0",
    "concrete-python": "2.10.0",
    "numpy": "1.26.4",
    "scikit-learn": "1.5.0",
    "pandas": "2.0.3",
    "xgboost": "1.6.2",
    "torch": "2.3.1+cpu",
    "SKSurrogate": "0.8.2",
    "platform": "linux/amd64",
}

METRICS: dict[str, dict[str, Any]] = {
    "classification": {
        "primary": "balanced_accuracy",
        "secondary": ["accuracy"],
        "scorer_direction": "higher_is_better",
    },
    "regression": {
        "primary": "r2",
        "secondary": ["neg_mean_absolute_error"],
        "scorer_direction": "higher_is_better",
        "report_mae_positive": True,
    },
}

CLIENT_PREPROCESSOR: dict[str, Any] = {
    "steps": [["scaler", "sklearn.preprocessing.StandardScaler"]],
    "fit_on": (
        "training partition only (per fold during CV; full development split for the finalist)"
    ),
    "target_transform": None,
}

MODEL_FAMILIES: dict[str, dict[str, dict[str, Any]]] = {
    "classification": {
        "LogisticRegression": {
            "space": {
                "C": {"kind": "log_uniform", "low": 1e-3, "high": 1e2},
            },
            "fixed": {"max_iter": 300},
        },
        "DecisionTreeClassifier": {
            "space": {
                "max_depth": {"kind": "int", "low": 1, "high": 6},
            },
            "fixed": {},
        },
        "RandomForestClassifier": {
            "space": {
                "max_depth": {"kind": "int", "low": 1, "high": 4},
                "n_estimators": {"kind": "int", "low": 2, "high": 8},
            },
            "fixed": {},
        },
        "XGBClassifier": {
            "space": {
                "max_depth": {"kind": "int", "low": 1, "high": 4},
                "n_estimators": {"kind": "int", "low": 2, "high": 8},
                "learning_rate": {"kind": "log_uniform", "low": 0.05, "high": 0.3},
            },
            "fixed": {"n_jobs": 1},
        },
    },
    "regression": {
        "Ridge": {
            "space": {
                "alpha": {"kind": "log_uniform", "low": 1e-3, "high": 1e2},
            },
            "fixed": {},
        },
        "DecisionTreeRegressor": {
            "space": {
                "max_depth": {"kind": "int", "low": 1, "high": 6},
            },
            "fixed": {},
        },
        "RandomForestRegressor": {
            "space": {
                "max_depth": {"kind": "int", "low": 1, "high": 4},
                "n_estimators": {"kind": "int", "low": 2, "high": 8},
            },
            "fixed": {},
        },
        "XGBRegressor": {
            "space": {
                "max_depth": {"kind": "int", "low": 1, "high": 4},
                "n_estimators": {"kind": "int", "low": 2, "high": 8},
                "learning_rate": {"kind": "log_uniform", "low": 0.05, "high": 0.3},
            },
            "fixed": {"n_jobs": 1},
        },
    },
}

ARMS: dict[str, dict[str, Any]] = {
    "baseline": {
        "description": "Standard plaintext AutoML -> post-hoc quantization and compilation",
        "search": {
            "optimizer": "SKSurrogate.structsearch.SurrogateRandomCV",
            "scoring": "plaintext_primary_metric",
            "fhe_knobs": "none (model hyperparameters only)",
            "folds": CV_FOLDS,
            "trials": SEARCH_TRIALS,
            "min_evals": MIN_EVAL_TRIALS,
            "trials_per_family": 5,
            "min_evals_per_family": 5,
            "search_structure": "one SurrogateRandomCV chain per model family, pooled",
            "search_seed": "split_seed + 2",
            "estimator_random_state": "split_seed + 3",
        },
        "post_hoc": {
            "compile_n_bits": 4,
            "error_knob": "concrete_ml_default",
            "rounding_threshold_bits": None,
            "retries_on_failure": 0,
            "sweep_n_bits": [2, 3, 4, 5, 6, 8],
        },
    },
    "hesurrogate": {
        "description": (
            "Simulation-scored (fhe='simulate'), circuit-profile-aware search "
            "(FHESurrogateSearch / FHEAML family)"
        ),
        "search": {
            "optimizer": "hesurrogate.core.search.FHESurrogateSearch",
            "estimator": "FHEScoringPipeline(simulate=True)",
            "scoring": "fhe_simulate_primary_metric",
            "fhe_knobs": {
                "n_bits": {"kind": "int", "low": 2, "high": 8},
                "p_error": {"kind": "log_uniform", "low": 1e-4, "high": 1e-1},
                "error_knob": "p_error",
                "rounding_threshold_bits": None,
                "structural_forbidden": {
                    "p_error_and_global_p_error_mutually_exclusive": True,
                    "max_depth_times_n_estimators": 32,
                },
            },
            "folds": CV_FOLDS,
            "trials": SEARCH_TRIALS,
            "min_evals": MIN_EVAL_TRIALS,
            "trials_per_family": 5,
            "min_evals_per_family": 5,
            "search_structure": "one FHESurrogateSearch chain per model family, pooled",
            "search_seed": "split_seed + 2",
            "estimator_random_state": "split_seed + 3",
        },
        "budget": {
            "max_bit_width": 24,
            "max_bootstrap_count": 128,
            "max_latency_ms": None,
            "require_compiled": True,
            "penalty": "hesurrogate.core.evaluation.FHEPenalty",
        },
        "final": {"compile_repeats": 2, "refit_on": "full_development_split"},
    },
}

EQUAL_BUDGET: dict[str, Any] = {
    "search_trials_per_dataset_arm": SEARCH_TRIALS,
    "trials_per_family": 5,
    "cv_folds": CV_FOLDS,
    "model_families_per_task": 4,
    "primary_metric_per_task": {
        "classification": METRICS["classification"]["primary"],
        "regression": METRICS["regression"]["primary"],
    },
    "splits": "identical train/test indices per dataset",
    "cv_splits": "identical fold assignments per dataset",
    "wall_clock_budget": None,
    "note": (
        "Equal budget is counted in candidate evaluations (20 trials x 3 folds per dataset "
        "and arm) and registered model families, never wall-clock seconds: compilation "
        "time is hardware-dependent and is reported as an outcome."
    ),
}

EXECUTION: dict[str, Any] = {
    "rows": 5,
    "row_selection": "sorted(test_idx)[:5]",
    "keygens": 2,
    "final_compile_repeats": 2,
    "classification_agreement": "fraction of rows where simulate label == execute label",
    "regression_divergence": ["max_abs_difference", "max_relative_difference"],
    "probability_divergence": "max absolute difference when predict_proba is available",
    "memory_guard_gb": 7.0,
    "failures": "recorded as failed rows with the error; never dropped",
}

FRONTIER: dict[str, Any] = {
    "score_source": "development CV score recorded during search (sealed test is not used)",
    "pairs": [
        ["primary_metric", "latency_ms_proxy"],
        ["primary_metric", "max_integer_bit_width"],
        ["primary_metric", "programmable_bootstrap_count"],
        ["primary_metric", "serialized_key_material_bytes_proxy"],
    ],
    "serialized_key_material_bytes_proxy": (
        "size_of_bootstrap_keys_bytes + size_of_keyswitch_keys_bytes from "
        "circuit.statistics (theoretical circuit metadata, not a keygen measurement; "
        "measured evaluation-key bytes are reported for finalists)"
    ),
    "latency_label": (
        "latency_ms_proxy is simulated (fhe='simulate') wall clock per row, never "
        "encrypted latency"
    ),
    "points": (
        "HESurrogate search trials (compiled every fold) plus the baseline post-hoc "
        "quantization sweep over the selected plaintext pipeline at n_bits in [2,3,4,5,6,8]"
    ),
    "dominance": "A dominates B iff A >= B on both objectives and strictly > on at least one",
    "finalist_table": (
        "sealed-test primary and secondary metrics for each arm's finalist (baseline at "
        "n_bits=4, HESurrogate best under the frozen budget), with measured compile time, "
        "keygen time, evaluation-key bytes, ciphertext bytes and per-row latency"
    ),
}

STATISTICS: dict[str, Any] = {
    "unit": "dataset",
    "paired_difference": "hesurrogate - baseline on the sealed-test primary metric",
    "pooled": ["mean", "median", "win_tie_loss"],
    "bootstrap": {
        "resamples": 10000,
        "interval": "percentile_95",
        "seed": MASTER_SEED + 1000,
    },
    "ties": "delta > 0 win, delta < 0 loss, delta == 0 tie",
    "per_task_breakdown": True,
    "significance_claims": "none; descriptive CIs only; no selective reporting",
    "failure_handling": (
        "failed finalists are reported as failures; pooled statistics use scored datasets "
        "with n_failures disclosed"
    ),
}


# --------------------------------------------------------------------- datasets
def _canonical_y(y: np.ndarray, task: str) -> np.ndarray:
    return np.ascontiguousarray(y, dtype="<i8" if task == "classification" else "<f8")


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one frozen dataset as ``(X float64, y int64|float64)``."""
    if name not in DATASET_LOADERS:
        raise KeyError(f"unknown benchmark dataset {name!r}; frozen set: {list(DATASET_NAMES)}")
    X, y = DATASET_LOADERS[name]()
    task = DATASET_TASKS[name]
    X = np.ascontiguousarray(X, dtype="<f8")
    y = _canonical_y(np.asarray(y), task)
    return X, y


def dataset_index(name: str) -> int:
    return DATASET_NAMES.index(name)


def split_seed(name: str) -> int:
    return MASTER_SEED + 10 * dataset_index(name)


def split_indices(name: str, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic sorted ``(train_idx, test_idx)`` over the dataset rows."""
    idx = np.arange(len(y), dtype=np.int64)
    stratify = y if DATASET_TASKS[name] == "classification" else None
    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_FRACTION,
        random_state=split_seed(name),
        stratify=stratify,
    )
    return np.sort(train_idx).astype(np.int64), np.sort(test_idx).astype(np.int64)


def _sha256_hex(*chunks: bytes) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def data_fingerprint(name: str, X: np.ndarray, y: np.ndarray) -> str:
    task = DATASET_TASKS[name]
    return _sha256_hex(
        b"hesurrogate-honest-benchmark-data-v1\0",
        name.encode("utf-8"),
        b"\0",
        np.ascontiguousarray(X, dtype="<f8").tobytes(),
        b"\0",
        _canonical_y(y, task).tobytes(),
    )


def split_fingerprint(name: str, train_idx: np.ndarray, test_idx: np.ndarray) -> str:
    return _sha256_hex(
        b"hesurrogate-honest-benchmark-split-v1\0",
        name.encode("utf-8"),
        b"\0",
        np.ascontiguousarray(train_idx, dtype="<i8").tobytes(),
        b"\0",
        np.ascontiguousarray(test_idx, dtype="<i8").tobytes(),
    )


def dataset_record(name: str) -> dict[str, Any]:
    X, y = load_dataset(name)
    task = DATASET_TASKS[name]
    train_idx, test_idx = split_indices(name, y)
    seed = split_seed(name)
    record: dict[str, Any] = {
        "name": name,
        "task": task,
        "source": DATASET_SOURCES[name],
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "target_min": round(float(np.min(y)), 6),
        "target_max": round(float(np.max(y)), 6),
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "test_fraction": TEST_FRACTION,
        "seeds": {
            "split": seed,
            "cv": seed + 1,
            "search": seed + 2,
            "estimator_random_state": seed + 3,
        },
        "metrics": METRICS[task],
        "data_sha256": data_fingerprint(name, X, y),
        "split_sha256": split_fingerprint(name, train_idx, test_idx),
    }
    if task == "classification":
        record["n_classes"] = int(np.unique(y).size)
        record["class_counts"] = [int(c) for c in np.bincount(y.astype(np.int64))]
    return record


# --------------------------------------------------------------------- protocol
def build_protocol() -> dict[str, Any]:
    """Build the frozen protocol definition (loads datasets for fingerprints)."""
    return {
        "name": "HESurrogate Honest FHE Benchmark",
        "version": PROTOCOL_VERSION,
        "frozen": FROZEN_DATE,
        "reference": "benchmarks/DESIGN.md",
        "master_seed": MASTER_SEED,
        "split": {
            "test_fraction": TEST_FRACTION,
            "cv_folds": CV_FOLDS,
            "cv_strategy": {
                "classification": "StratifiedKFold",
                "regression": "KFold",
            },
            "index_selection": "sorted ascending after train_test_split",
            "calibration_inputset": "training fold / development split only",
            "sealed_test_reuse": (
                "metrics computed once per finalist; the 5 execution rows are "
                "sorted(test_idx)[:5]"
            ),
        },
        "environment_pins": ENVIRONMENT_PINS,
        "client_preprocessor": CLIENT_PREPROCESSOR,
        "metrics": METRICS,
        "model_families": MODEL_FAMILIES,
        "arms": ARMS,
        "equal_budget": EQUAL_BUDGET,
        "datasets": [dataset_record(name) for name in DATASET_NAMES],
        "execution": EXECUTION,
        "frontier": FRONTIER,
        "statistics": STATISTICS,
    }


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def protocol_document() -> dict[str, Any]:
    """Frozen protocol plus its canonical SHA-256 fingerprint."""
    protocol = build_protocol()
    digest = hashlib.sha256(_canonical_json(protocol).encode("utf-8")).hexdigest()
    return {"protocol_sha256": digest, "protocol": protocol}


# Frozen expected fingerprints (filled from the 2026-12-26 run on the pinned stack).
EXPECTED_PROTOCOL_SHA256 = "9d8c55eb3f3e71d2a3ed09828d234482b167e083db17fdd5cc5454aa429036d1"
EXPECTED_DATASET_SHA256: dict[str, str] = {
    "breast_cancer": "bd8e8a4b04893985b870419bceccba58e1233c64013d34485306741c84e2684d",
    "wine": "7e1b922605516256ddff86fd4add4f2fd7d2587d8eabaf043f306ebbf3fc1dd1",
    "iris": "f0b2e84a43719c5bb5091472ea5038bdf77676398f7ef6e113f17ce40b2c5bcd",
    "synthetic_binary": "805855257d4b26c9c9d432fc6ecde56676d180735ab994f440c3bbc2ae9fea9e",
    "diabetes": "88ab7dd5bc13287a3425c840f08a9bd75194e46f74989faaad9c7346e879fc1d",
    "friedman1": "29fb88b4ce6d0a962578d09af5618f042fbc810040ea5e172a2d517dd76a0ab9",
    "friedman2": "4ed05730aee60984b54f1cd04360dbc8b568405424154833fe72ea483a3b4f40",
    "synthetic_linear": "5c2c4063a484c6d8f3a0f3afc934b557b33b051eda225162063ca3c3c6a2c2f5",
}
EXPECTED_SPLIT_SHA256: dict[str, str] = {
    "breast_cancer": "44078307bbd49f2172ddd46e47a6b135b67b3e33e47594c71ffc8bbbca63df21",
    "wine": "c1a44c8428d6a38fdf290db40e23f14371835f9bb85724d0ddb812625f5a9823",
    "iris": "8d69a53e1d6916c63f99ec454133032afbae85fcca81d1055ebe6c57e5ddb3b8",
    "synthetic_binary": "f2ebdd1e26e8c65502eac7ad40cc857db98a7abd3af30c43ebaa18d2e0046eed",
    "diabetes": "b4606fc3851c705b3ed70235dedc4cc2d95650f772197c468b411401ad2ceda1",
    "friedman1": "bfbef9b02807d28d667b4688f83039005ed5bf8eb6cbef282de34eae717d7844",
    "friedman2": "e244eb2699f7017e6cb02dba126d5306ae7fbd0aa3ce7d572c5d3ea7b7a6160a",
    "synthetic_linear": "a6dcefcce32a8e061793a57000f9853dcc5363b8711b8e9097531837a447f0cc",
}


def verify_protocol(check_pins: bool = True) -> dict[str, Any]:
    """Recompute the protocol and report every mismatch against the frozen pins."""
    errors: list[str] = []
    warnings: list[str] = []
    doc = protocol_document()
    if EXPECTED_PROTOCOL_SHA256:
        if doc["protocol_sha256"] != EXPECTED_PROTOCOL_SHA256:
            errors.append(
                f"protocol_sha256 {doc['protocol_sha256']} != pinned {EXPECTED_PROTOCOL_SHA256}"
            )
    else:
        warnings.append("protocol_sha256 not pinned yet")

    records = doc["protocol"]["datasets"]
    if len(records) != 8:
        errors.append(f"expected 8 datasets, got {len(records)}")
    tasks = [r["task"] for r in records]
    if tasks.count("classification") != 4 or tasks.count("regression") != 4:
        errors.append(f"expected 4 classification + 4 regression, got {tasks}")

    for record in records:
        name = record["name"]
        expected_data = EXPECTED_DATASET_SHA256.get(name, "")
        if expected_data:
            if record["data_sha256"] != expected_data:
                errors.append(
                    f"{name}: data_sha256 {record['data_sha256']} != pinned {expected_data}"
                )
        else:
            warnings.append(f"{name}: data_sha256 not pinned yet")
        expected_split = EXPECTED_SPLIT_SHA256.get(name, "")
        if expected_split:
            if record["split_sha256"] != expected_split:
                errors.append(
                    f"{name}: split_sha256 {record['split_sha256']} != pinned {expected_split}"
                )
        else:
            warnings.append(f"{name}: split_sha256 not pinned yet")

    if check_pins:
        for package, expected in ENVIRONMENT_PINS.items():
            if package in {"python", "platform"}:
                continue
            try:
                installed = version(package)
            except PackageNotFoundError:
                errors.append(f"package {package} is not installed (expected {expected})")
                continue
            if installed != expected:
                base_installed = installed.split("+", 1)[0]
                base_expected = expected.split("+", 1)[0]
                if base_installed != base_expected:
                    errors.append(f"{package} {installed} != pinned {expected}")
                elif installed.split("+", 1)[-1] != expected.split("+", 1)[-1]:
                    warnings.append(
                        f"{package} {installed}: local build differs from pinned {expected}"
                    )

        import platform as _platform

        if _platform.python_version() != ENVIRONMENT_PINS["python"]:
            warnings.append(
                f"python {_platform.python_version()} != pinned {ENVIRONMENT_PINS['python']}"
            )

    arms = doc["protocol"]["arms"]
    if arms["baseline"]["search"]["trials"] != arms["hesurrogate"]["search"]["trials"]:
        errors.append("arms have different trial budgets")
    if arms["baseline"]["search"]["folds"] != arms["hesurrogate"]["search"]["folds"]:
        errors.append("arms have different CV folds")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "protocol_sha256": doc["protocol_sha256"],
        "n_datasets": len(records),
        "datasets": [
            {
                "name": r["name"],
                "task": r["task"],
                "n_rows": r["n_rows"],
                "n_features": r["n_features"],
                "n_test": r["n_test"],
                "data_sha256": r["data_sha256"],
                "split_sha256": r["split_sha256"],
            }
            for r in records
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="honest_benchmark.py",
        description=(
            "HESurrogate Honest FHE Benchmark frozen protocol (G2.1). "
            "Use --protocol to print it, --check to verify pins and dataset fingerprints."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--protocol",
        action="store_true",
        help="print the frozen protocol JSON document (default)",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify dataset/split/protocol fingerprints and installed environment pins",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="run the frozen benchmark protocol and write benchmarks/honest_benchmark.{json,md}",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="dataset worker processes for --run (default: cpu_count // 4, capped at 8)",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="optional working directory for --run checkpoints and per-dataset results",
    )
    parser.add_argument("--compact", action="store_true", help="single-line JSON")
    args = parser.parse_args(argv)

    if args.run:
        from pathlib import Path as _Path

        here = str(_Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from honest_benchmark_run import run_benchmark

        return run_benchmark(workers=args.workers, run_dir=args.run_dir)

    if args.check:
        report = verify_protocol(check_pins=True)
        print(json.dumps(report, indent=None if args.compact else 2, sort_keys=True))
        return 0 if report["ok"] else 1

    doc = protocol_document()
    print(json.dumps(doc, indent=None if args.compact else 2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
