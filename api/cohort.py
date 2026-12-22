"""Multi-dataset (cohort) plaintext EDA.

Everything here runs on the **client side** of the FHE boundary, in plaintext: cohorts
are development data and every number is descriptive statistics. No function in this
module imports `concrete` or `torch`; no identifier or raw row crosses the FHE boundary.

Task 1 provides:

* :func:`bh_adjust` — Benjamini–Hochberg, Holm or no multiple-testing correction for a
  family of $p$-values, preserving missing entries.
* :func:`schema_comparison` — the data-free structural layer of a cohort comparison:
  column sets, coarse kinds and dtype mismatches, missingness, duplicate counts, target
  composition with total variation, and per-feature numeric ranges/deciles (including
  the share of a dataset outside the declared reference's bracket).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["bh_adjust", "schema_comparison"]

_CORRECTION_METHODS = {"bh", "holm", "none"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _column_kind(series: pd.Series) -> str:
    """Coarse kind matching :func:`api.profile._deduced_types`."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if series.nunique(dropna=True) <= max(20, int(0.05 * len(series))):
        return "categorical"
    return "text"


def _schema_hash(frame: pd.DataFrame) -> str:
    identity = {
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(frame[column].dtype) for column in frame.columns},
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finite_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    finite = _finite_values(series)
    if finite.size == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "deciles": None,
            "reason": "no_finite_values",
        }
    deciles = np.quantile(finite, np.linspace(0.0, 1.0, 11))
    return {
        "count": int(finite.size),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "deciles": [float(value) for value in deciles],
    }


def bh_adjust(
    p_values: Iterable[float | None],
    *,
    method: str = "bh",
) -> list[float | None]:
    """Adjust a family of $p$-values for multiple testing.

    Args:
        p_values: Raw $p$-values. ``None`` and ``NaN`` entries are treated as missing
            tests: they are excluded from the family size and preserved as ``None``.
        method: ``"bh"`` (Benjamini–Hochberg FDR), ``"holm"`` (Holm step-down FWER), or
            ``"none"``.

    Returns:
        Adjusted values in input order, each in $[0, 1]$ or ``None``.

    Raises:
        ValueError: for an unknown method, a non-numeric value, or a value outside
            $[0, 1]$.

    Notes:
        Pure helper; runs client-side in plaintext and never sees FHE state.
    """
    normalized = str(method).lower()
    if normalized not in _CORRECTION_METHODS:
        raise ValueError(
            f"unknown correction method {method!r}; expected one of {sorted(_CORRECTION_METHODS)}"
        )
    values: list[float | None] = []
    for value in p_values:
        if value is None:
            values.append(None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"p-value {value!r} is not numeric") from error
        if np.isnan(number):
            values.append(None)
            continue
        if not np.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(f"p-value {number!r} is outside [0, 1]")
        values.append(number)

    adjusted: list[float | None] = [None] * len(values)
    indexed = [(index, value) for index, value in enumerate(values) if value is not None]
    family_size = len(indexed)
    if family_size == 0:
        return adjusted
    if normalized == "none":
        for index, value in indexed:
            adjusted[index] = value
        return adjusted

    order = sorted(indexed, key=lambda item: item[1])
    if normalized == "bh":
        running = 1.0
        for rank in range(family_size, 0, -1):
            index, value = order[rank - 1]
            running = min(running, value * family_size / rank)
            adjusted[index] = min(1.0, running)
    else:  # holm
        running = 0.0
        for rank in range(1, family_size + 1):
            index, value = order[rank - 1]
            running = max(running, min(1.0, value * (family_size - rank + 1)))
            adjusted[index] = running
    return adjusted


def _validate_frames(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    if not isinstance(frames, Mapping):
        raise TypeError("frames must be a mapping of dataset name to pandas DataFrame")
    if not frames:
        raise ValueError("frames must contain at least one dataset")
    validated: dict[str, pd.DataFrame] = {}
    for name, frame in frames.items():
        if not isinstance(name, str) or not name:
            raise ValueError("dataset names must be non-empty strings")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{name} frame must contain at least one row")
        validated[name] = frame
    return validated


def _target_block(
    frames: dict[str, pd.DataFrame],
    target: str | None,
    reference: str,
) -> dict[str, Any]:
    names = list(frames)
    if target is None:
        return {
            "column": None,
            "present": {name: False for name in names},
            "composition": {},
            "total_variation": {},
        }
    columns_by_dataset = {
        name: {str(column): column for column in frame.columns} for name, frame in frames.items()
    }
    present = {name: target in columns_by_dataset[name] for name in names}
    if not any(present.values()):
        raise ValueError(f"target column {target!r} is not present in any dataset")

    composition: dict[str, Any] = {}
    for name in names:
        if not present[name]:
            composition[name] = None
            continue
        series = frames[name][columns_by_dataset[name][target]].dropna()
        total = int(series.size)
        counts_raw = series.value_counts(dropna=True)
        counts = {str(label): int(count) for label, count in counts_raw.items()}
        ordered = sorted(counts)
        composition[name] = {
            "n": total,
            "missing": int(frames[name][columns_by_dataset[name][target]].isna().sum()),
            "n_unique": int(series.nunique(dropna=True)),
            "counts": {label: counts[label] for label in ordered},
            "shares": {
                label: (float(counts[label]) / total if total else None) for label in ordered
            },
        }

    reference_composition = composition[reference]
    total_variation: dict[str, float | None] = {}
    for name in names:
        candidate = composition[name]
        if (
            candidate is None
            or reference_composition is None
            or not candidate["n"]
            or not reference_composition["n"]
        ):
            total_variation[name] = None
            continue
        labels = sorted(set(reference_composition["shares"]) | set(candidate["shares"]))
        distance = 0.5 * sum(
            abs(
                float(reference_composition["shares"].get(label, 0.0))
                - float(candidate["shares"].get(label, 0.0))
            )
            for label in labels
        )
        total_variation[name] = float(distance)
    return {
        "column": target,
        "present": present,
        "composition": composition,
        "total_variation": total_variation,
    }


def schema_comparison(
    frames: Mapping[str, pd.DataFrame],
    *,
    target: str | None = None,
    ignored: Iterable[str] = (),
    reference: str | None = None,
) -> dict[str, Any]:
    """Structural, data-free comparison of $K \\ge 1$ datasets.

    Covers column sets, coarse column kinds and mismatches, missingness rates,
    duplicate rows, target composition (with total variation against the declared
    reference), and per-feature numeric ranges/deciles including the share outside the
    reference bracket. Marginal distribution tests live in the cohort comparison layer,
    not here.

    Args:
        frames: Mapping of dataset name to DataFrame (insertion order sets the declared
            dataset order). All frames must be non-empty.
        target: Optional target column. Must appear in at least one dataset; datasets
            without it are reported as absent.
        ignored: Columns excluded from feature ranges and marked ``"ignored"`` in the
            missingness roles.
        reference: Dataset used as the baseline for total variation and numeric
            brackets. Defaults to the first dataset in ``frames``.

    Returns:
        A JSON-safe payload (no ``NaN``/``Infinity``); every analytic block is
        deterministic and the provenance block carries the reference name and row counts.

    Raises:
        TypeError: if ``frames`` is not a mapping or a value is not a DataFrame.
        ValueError: for an empty mapping or frame, an invalid reference, or a target
            absent from every dataset.

    Notes:
        Runs client-side in plaintext; the payload describes data, not circuits.
    """
    validated = _validate_frames(frames)
    names = list(validated)
    if reference is None:
        reference = names[0]
    if reference not in validated:
        raise ValueError(f"reference {reference!r} is not one of the datasets {names}")
    ignored_names = sorted({str(column) for column in ignored})
    ignored_set = set(ignored_names)

    columns_by_dataset = {
        name: {str(column): column for column in frame.columns} for name, frame in validated.items()
    }
    common = sorted(
        set.intersection(*(set(columns) for columns in columns_by_dataset.values()))
    )
    union = sorted(set.union(*(set(columns) for columns in columns_by_dataset.values())))
    only = {name: sorted(set(columns_by_dataset[name]) - set(common)) for name in names}

    overview = []
    for name in names:
        frame = validated[name]
        duplicates = int(frame.duplicated().sum())
        overview.append(
            {
                "dataset": name,
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "duplicate_rows": duplicates,
                "duplicate_rate": float(duplicates / len(frame)),
                "schema_hash": _schema_hash(frame),
            }
        )

    column_types: dict[str, dict[str, str | None]] = {}
    for column in union:
        column_types[column] = {}
        for name in names:
            source = columns_by_dataset[name].get(column)
            column_types[column][name] = (
                _column_kind(validated[name][source]) if source is not None else None
            )
    type_mismatches = []
    for column in union:
        kinds = [kind for kind in column_types[column].values() if kind is not None]
        if len(set(kinds)) > 1:
            type_mismatches.append(
                {
                    "column": column,
                    "types": dict(column_types[column]),
                    "reason": "kind_mismatch",
                }
            )

    missingness = []
    for column in union:
        rates: dict[str, float] = {}
        for name in names:
            source = columns_by_dataset[name].get(column)
            rates[name] = (
                float(validated[name][source].isna().mean()) if source is not None else 1.0
            )
        values = list(rates.values())
        role = (
            "target"
            if target is not None and column == str(target)
            else "ignored"
            if column in ignored_set
            else "feature"
        )
        missingness.append(
            {
                "column": column,
                "role": role,
                "datasets": rates,
                "min_rate": float(min(values)),
                "max_rate": float(max(values)),
                "spread": float(max(values) - min(values)),
            }
        )

    numeric_columns = [
        column
        for column in common
        if (target is None or column != str(target))
        and column not in ignored_set
        and all(column_types[column][name] == "numeric" for name in names)
    ]
    numeric_ranges = []
    for column in numeric_columns:
        summaries = {
            name: _numeric_summary(validated[name][columns_by_dataset[name][column]])
            for name in names
        }
        reference_summary = summaries[reference]
        outside: dict[str, float | None] = {}
        for name in names:
            summary = summaries[name]
            if (
                summary["count"] == 0
                or summary["min"] is None
                or summary["max"] is None
                or reference_summary["count"] == 0
                or reference_summary["min"] is None
                or reference_summary["max"] is None
            ):
                outside[name] = None
                continue
            finite = _finite_values(validated[name][columns_by_dataset[name][column]])
            lower = float(reference_summary["min"])
            upper = float(reference_summary["max"])
            outside[name] = float(np.mean((finite < lower) | (finite > upper)))
        numeric_ranges.append(
            {
                "column": column,
                "datasets": summaries,
                "outside_reference_share": outside,
            }
        )

    return {
        "mode": "plaintext",
        "reference": reference,
        "datasets": names,
        "ignored_columns": ignored_names,
        "rows": {name: int(len(validated[name])) for name in names},
        "columns": {"common": common, "union": union, "only": only},
        "overview": overview,
        "column_types": column_types,
        "type_mismatches": type_mismatches,
        "missingness": missingness,
        "target": _target_block(validated, target, reference),
        "numeric_ranges": numeric_ranges,
        "provenance": {
            "generated_at": _now(),
            "reference": reference,
            "datasets": names,
            "rows": {name: int(len(validated[name])) for name in names},
            "mode": "plaintext",
            "row_sampling": {"method": "full"},
        },
    }
