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
* :func:`compare_marginal` — the per-feature marginal layer: numeric KS, PSI,
  Wasserstein, Cliff's delta and Hodges–Lehmann shift with seeded bootstrap CIs;
  categorical chi-square (Monte Carlo when expected counts are small), Cramér's V,
  total variation, Jensen–Shannon divergence and unseen-category rate; effect-size
  flags and a within-pair multiple-testing correction.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .eda import _cliffs_delta, _psi, _sample

__all__ = ["bh_adjust", "compare_marginal", "schema_comparison"]

_CORRECTION_METHODS = {"bh", "holm", "none"}

#: Pre-registered effect-size flag thresholds (recorded in every marginal payload).
PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
CLIFFS_SMALL = 0.147
CLIFFS_MEDIUM = 0.33
CRAMERS_SMALL = 0.10
CRAMERS_MEDIUM = 0.30
TV_SMALL = 0.10
TV_MEDIUM = 0.25
MAX_CATEGORICAL_LEVELS = 50
MIN_EXPECTED = 5.0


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


# --- marginal comparison (:func:`compare_marginal`) ---------------------------------


def _column_rng(seed: int, column: str) -> np.random.Generator:
    """Per-column RNG so bootstrap results do not depend on feature ordering."""
    fingerprint = zlib.crc32(str(column).encode("utf-8"))
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(fingerprint)]))


def _percentile_interval(values: list[float], reps: int) -> list[float] | None:
    if not values or len(values) < max(10, reps // 4):
        return None
    low, high = np.quantile(values, [0.025, 0.975])
    return [float(low), float(high)]


def _excludes_zero(interval: list[float] | None) -> bool:
    return interval is not None and (interval[0] > 0.0 or interval[1] < 0.0)


def _psi_severity(value: float | None) -> str | None:
    if value is None or not np.isfinite(value):
        return None
    if value >= PSI_MAJOR:
        return "major"
    if value >= PSI_MODERATE:
        return "moderate"
    return None


def _magnitude_severity(value: float | None, small: float, medium: float) -> str | None:
    if value is None or not np.isfinite(value):
        return None
    magnitude = abs(float(value))
    if magnitude >= medium:
        return "medium"
    if magnitude >= small:
        return "small"
    return None


def _jensen_shannon(left_shares: np.ndarray, right_shares: np.ndarray) -> float:
    """Jensen–Shannon divergence in bits (base-2 logarithms, range $[0, 1]$)."""
    midpoint = 0.5 * (left_shares + right_shares)

    def contribution(shares: np.ndarray) -> float:
        mask = shares > 0
        return float(np.sum(shares[mask] * np.log2(shares[mask] / midpoint[mask])))

    value = 0.5 * (contribution(left_shares) + contribution(right_shares))
    return float(max(0.0, value))


def _hodges_lehmann(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    max_side: int = 400,
    max_pairs: int = 1_000_000,
) -> tuple[float | None, bool]:
    """Median of pairwise ``right - left`` differences (bounded by subsampling)."""
    if left.size == 0 or right.size == 0:
        return None, False
    subsampled = False
    if left.size * right.size > max_pairs or left.size > max_side or right.size > max_side:
        if left.size > max_side:
            left = rng.choice(left, max_side, replace=False)
            subsampled = True
        if right.size > max_side:
            right = rng.choice(right, max_side, replace=False)
            subsampled = True
    differences = right[:, None] - left[None, :]
    return float(np.median(differences)), subsampled


def _bootstrap_numeric(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    reps: int,
    subsample: int,
) -> tuple[list[float] | None, list[float] | None]:
    """Percentile bootstrap CIs for Cliff's delta and the Hodges–Lehmann shift."""
    if reps <= 0:
        return None, None
    left_cap, right_cap = left, right
    if subsample and subsample > 0:
        if left_cap.size > subsample:
            left_cap = rng.choice(left_cap, subsample, replace=False)
        if right_cap.size > subsample:
            right_cap = rng.choice(right_cap, subsample, replace=False)
    delta_values: list[float] = []
    shift_values: list[float] = []
    for _ in range(reps):
        sample_left = left_cap[rng.integers(0, left_cap.size, left_cap.size)]
        sample_right = right_cap[rng.integers(0, right_cap.size, right_cap.size)]
        delta = _cliffs_delta(sample_right, sample_left)
        if delta is not None:
            delta_values.append(float(delta))
        shift_values.append(
            float(np.median(sample_right[:, None] - sample_left[None, :]))
        )
    return _percentile_interval(delta_values, reps), _percentile_interval(shift_values, reps)


def _bootstrap_categorical(
    left_codes: np.ndarray,
    right_codes: np.ndarray,
    n_levels: int,
    rng: np.random.Generator,
    reps: int,
    subsample: int,
) -> tuple[list[float] | None, list[float] | None]:
    """Percentile bootstrap CIs for total variation and Cramér's V."""
    if reps <= 0:
        return None, None
    left, right = left_codes, right_codes
    if subsample and subsample > 0:
        if left.size > subsample:
            left = rng.choice(left, subsample, replace=False)
        if right.size > subsample:
            right = rng.choice(right, subsample, replace=False)
    tv_values: list[float] = []
    v_values: list[float] = []
    for _ in range(reps):
        sample_left = left[rng.integers(0, left.size, left.size)]
        sample_right = right[rng.integers(0, right.size, right.size)]
        left_counts = np.bincount(sample_left, minlength=n_levels).astype(float)
        right_counts = np.bincount(sample_right, minlength=n_levels).astype(float)
        left_shares = left_counts / left_counts.sum()
        right_shares = right_counts / right_counts.sum()
        tv_values.append(float(0.5 * np.abs(left_shares - right_shares).sum()))
        table = np.vstack([left_counts, right_counts])
        column_totals = table.sum(axis=0)
        total = float(table.sum())
        if total <= 0 or int(np.count_nonzero(column_totals)) < 2:
            continue
        expected = np.outer(table.sum(axis=1), column_totals) / total
        mask = expected > 0
        chi2 = float(np.sum((table[mask] - expected[mask]) ** 2 / expected[mask]))
        v_values.append(float(np.sqrt(chi2 / total)))
    return (
        _percentile_interval(tv_values, reps),
        _percentile_interval(v_values, reps),
    )


def _monte_carlo_chi_square(
    table: np.ndarray,
    rng: np.random.Generator,
    reps: int,
) -> tuple[float, float]:
    """Pearson chi-square statistic with a permutation-free Monte Carlo p-value."""
    left_counts = table[0].astype(np.int64)
    right_counts = table[1].astype(np.int64)
    column_totals = (left_counts + right_counts).astype(np.int64)
    total = int(column_totals.sum())
    n_left = int(left_counts.sum())
    row_totals = np.array([float(n_left), float(total - n_left)])
    expected = np.outer(row_totals, column_totals.astype(float)) / total
    observed = float(np.sum((table - expected) ** 2 / expected))
    exceed = 0
    for _ in range(reps):
        draw = rng.multivariate_hypergeometric(column_totals, n_left).astype(float)
        simulated = np.vstack([draw, column_totals.astype(float) - draw])
        statistic = float(np.sum((simulated - expected) ** 2 / expected))
        if statistic >= observed - 1e-12:
            exceed += 1
    return observed, (1.0 + exceed) / (reps + 1.0)


def _base_row(
    column: str,
    kind: str | None,
    reason: str | None = None,
    n_reference: int | None = None,
    n_current: int | None = None,
) -> dict[str, Any]:
    return {
        "column": column,
        "kind": kind,
        "reason": reason,
        "n_reference": n_reference,
        "n_current": n_current,
        "raw_p": None,
        "q_value": None,
        "flagged": False,
        "flags": [],
        "significant": False,
    }


def _numeric_row(
    column: str,
    reference_series: pd.Series,
    current_series: pd.Series,
    *,
    seed: int,
    bootstrap: int,
    bootstrap_subsample: int,
    min_finite: int,
) -> dict[str, Any]:
    left = _finite_values(reference_series)
    right = _finite_values(current_series)
    row = _base_row(
        column,
        "numeric",
        n_reference=int(left.size),
        n_current=int(right.size),
    )
    if left.size < min_finite or right.size < min_finite:
        row["reason"] = "too_few_finite_values"
        return row

    ks = stats.ks_2samp(left, right)
    psi = _psi(left, right)
    wasserstein = float(stats.wasserstein_distance(left, right))
    pooled_sd = float(np.sqrt((np.var(left) + np.var(right)) / 2.0))
    normalized = wasserstein / pooled_sd if pooled_sd > 0 else None
    delta = _cliffs_delta(right, left)
    rng = _column_rng(seed, column)
    shift, shift_subsampled = _hodges_lehmann(left, right, rng)
    delta_ci, shift_ci = _bootstrap_numeric(left, right, rng, bootstrap, bootstrap_subsample)

    psi_severity = _psi_severity(psi)
    delta_severity = _magnitude_severity(delta, CLIFFS_SMALL, CLIFFS_MEDIUM)
    flags: list[str] = []
    if psi_severity is not None:
        flags.append(f"psi_{psi_severity}")
    if delta_severity is not None and _excludes_zero(delta_ci):
        flags.append(f"cliffs_delta_{delta_severity}")

    row.update(
        {
            "reason": None,
            "raw_p": float(ks.pvalue),
            "ks_statistic": float(ks.statistic),
            "psi": None if psi is None else float(psi),
            "psi_severity": psi_severity,
            "wasserstein_distance": wasserstein,
            "wasserstein_normalized": None if normalized is None else float(normalized),
            "cliffs_delta": None if delta is None else float(delta),
            "cliffs_delta_ci": delta_ci,
            "cliffs_delta_severity": delta_severity,
            "hodges_lehmann_shift": shift,
            "hodges_lehmann_ci": shift_ci,
            "hodges_lehmann_subsampled": bool(shift_subsampled),
            "mean_reference": float(np.mean(left)),
            "mean_current": float(np.mean(right)),
            "flags": flags,
            "flagged": bool(flags),
        }
    )
    return row


def _categorical_row(
    column: str,
    reference_series: pd.Series,
    current_series: pd.Series,
    *,
    seed: int,
    bootstrap: int,
    bootstrap_subsample: int,
    mc_reps: int,
) -> dict[str, Any]:
    left = reference_series.astype("string").fillna("<missing>")
    right = current_series.astype("string").fillna("<missing>")
    n_reference = int(len(left))
    n_current = int(len(right))
    row = _base_row(
        column,
        "categorical",
        n_reference=n_reference,
        n_current=n_current,
    )
    levels = sorted(set(left.unique()) | set(right.unique()), key=str)
    n_levels = len(levels)
    index = {level: position for position, level in enumerate(levels)}
    left_codes = np.fromiter(
        (index[value] for value in left), dtype=np.int64, count=n_reference
    )
    right_codes = np.fromiter(
        (index[value] for value in right), dtype=np.int64, count=n_current
    )
    left_counts = np.bincount(left_codes, minlength=n_levels).astype(float)
    right_counts = np.bincount(right_codes, minlength=n_levels).astype(float)
    left_shares = left_counts / left_counts.sum()
    right_shares = right_counts / right_counts.sum()
    total_variation = float(0.5 * np.abs(left_shares - right_shares).sum())
    jensen_shannon = _jensen_shannon(left_shares, right_shares)
    seen = left_counts > 0
    unseen_rate = float(right_counts[~seen].sum() / right_counts.sum())
    row.update(
        {
            "levels": n_levels,
            "total_variation": total_variation,
            "jensen_shannon": jensen_shannon,
            "unseen_category_rate": unseen_rate,
        }
    )
    if n_levels < 2:
        row["reason"] = "insufficient_levels"
        return row
    if n_levels > MAX_CATEGORICAL_LEVELS:
        row["reason"] = "too_many_levels"
        return row

    table = np.vstack([left_counts, right_counts])
    total = float(table.sum())
    row_totals = table.sum(axis=1)
    column_totals = table.sum(axis=0)
    expected = np.outer(row_totals, column_totals) / total
    min_expected = float(expected.min())
    rng = _column_rng(seed, column)
    if min_expected < MIN_EXPECTED:
        chi2, p_value = _monte_carlo_chi_square(table, rng, mc_reps)
        p_method = "monte_carlo"
        mc_used: int | None = mc_reps
    else:
        chi2_raw, p_raw, _, _ = stats.chi2_contingency(table, correction=False)
        chi2, p_value = float(chi2_raw), float(p_raw)
        p_method = "chi_square"
        mc_used = None
    cramers_v = (
        float(np.sqrt(chi2 / (total * min(table.shape[0] - 1, table.shape[1] - 1))))
        if total > 0
        else None
    )
    tv_ci, v_ci = _bootstrap_categorical(
        left_codes, right_codes, n_levels, rng, bootstrap, bootstrap_subsample
    )
    v_severity = _magnitude_severity(cramers_v, CRAMERS_SMALL, CRAMERS_MEDIUM)
    tv_severity = _magnitude_severity(total_variation, TV_SMALL, TV_MEDIUM)
    flags: list[str] = []
    if v_severity is not None and _excludes_zero(v_ci):
        flags.append(f"cramers_v_{v_severity}")
    if tv_severity is not None and _excludes_zero(tv_ci):
        flags.append(f"total_variation_{tv_severity}")
    row.update(
        {
            "reason": None,
            "raw_p": p_value,
            "chi2": chi2,
            "p_method": p_method,
            "mc_reps": mc_used,
            "min_expected": min_expected,
            "cramers_v": cramers_v,
            "cramers_v_ci": v_ci,
            "total_variation_ci": tv_ci,
            "cramers_v_severity": v_severity,
            "total_variation_severity": tv_severity,
            "flags": flags,
            "flagged": bool(flags),
        }
    )
    return row


def compare_marginal(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    features: Iterable[str] | None = None,
    target: str | None = None,
    ignored: Iterable[str] = (),
    max_rows: int | None = 5000,
    max_columns: int = 50,
    seed: int = 0,
    alpha: float = 0.05,
    correction: str = "bh",
    bootstrap: int = 200,
    bootstrap_subsample: int = 400,
    mc_reps: int = 500,
    min_finite: int = 8,
) -> dict[str, Any]:
    """Compare the marginal distribution of every feature between two datasets.

    Numeric features report the two-sample Kolmogorov–Smirnov test, PSI with decile
    bins taken from the declared reference, the Wasserstein-1 distance (raw and
    normalized by the pooled standard deviation), Cliff's delta and the
    Hodges–Lehmann shift (both with seeded percentile bootstrap CIs). Categorical
    features report a Pearson chi-square test of homogeneity (Monte Carlo when any
    expected count is below 5), Cramér's V, total variation, Jensen–Shannon divergence
    (base-2, range $[0, 1]$) and the unseen-category rate.

    Effect-size flags use the pre-registered thresholds recorded in the returned
    payload; Cliff's delta and categorical V/TV flags additionally require the
    bootstrap CI to exclude zero. ``raw_p`` and ``q_value`` are both reported; the
    family for the correction is every testable feature in this pair (a multi-pair
    comparison re-applies the correction across its full feature×pair family).

    Args:
        reference, current: Non-empty DataFrames; ``reference`` defines PSI bins.
        features: Explicit columns to compare (absent columns are reported with
            ``reason="missing_column"``). ``None`` compares sorted common columns
            excluding ``target`` and ``ignored``.
        target: Target column excluded from auto-discovered features.
        ignored: Columns excluded from auto-discovered features.
        max_rows: Per-dataset row cap (deterministic sample, ``seed``); ``None`` = full.
        max_columns: Cap on auto-discovered features (reported as truncated in provenance).
        seed: Seed for row sampling and per-column bootstrap RNGs.
        alpha: Significance level applied to the corrected ``q_value``.
        correction: ``"bh"`` (default), ``"holm"`` or ``"none"``.
        bootstrap: Bootstrap replicates for CIs (``0`` disables bootstrap CIs).
        bootstrap_subsample: Per-side cap on rows used in each bootstrap replicate.
        mc_reps: Monte Carlo replicates for the small-expected-count chi-square guard.
        min_finite: Minimum finite numeric values per side before a test is attempted.

    Returns:
        A JSON-safe payload with one row per feature (sorted by column), unified
        ``raw_p``/``q_value``/``flags``/``flagged``/``significant`` fields, the
        thresholds used and provenance.
    """
    for name, frame in (("reference", reference), ("current", current)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{name} frame must contain at least one row")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    method = str(correction).lower()
    if method not in _CORRECTION_METHODS:
        raise ValueError(
            f"unknown correction method {correction!r}; expected one of "
            f"{sorted(_CORRECTION_METHODS)}"
        )
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive or None")
    if max_columns <= 0:
        raise ValueError("max_columns must be positive")
    if bootstrap < 0:
        raise ValueError("bootstrap must be non-negative")
    if mc_reps < 1:
        raise ValueError("mc_reps must be at least 1")
    if min_finite < 2:
        raise ValueError("min_finite must be at least 2")

    ignored_names = {str(column) for column in ignored}
    reference_columns = {str(column): column for column in reference.columns}
    current_columns = {str(column): column for column in current.columns}
    if features is None:
        candidates = sorted(
            column
            for column in reference_columns
            if column in current_columns
            and column != (None if target is None else str(target))
            and column not in ignored_names
        )
        truncated = len(candidates) > max_columns
        selected = candidates[:max_columns]
    else:
        selected = [str(column) for column in features]
        truncated = False

    reference_sample, reference_sampled = _sample(reference, max_rows, seed)
    current_sample, current_sampled = _sample(current, max_rows, seed)

    rows: list[dict[str, Any]] = []
    for column in selected:
        if column not in reference_columns or column not in current_columns:
            rows.append(_base_row(column, None, "missing_column"))
            continue
        reference_series = reference_sample[reference_columns[column]]
        current_series = current_sample[current_columns[column]]
        reference_kind = _column_kind(reference_series)
        current_kind = _column_kind(current_series)
        if reference_kind == "numeric" and current_kind == "numeric":
            rows.append(
                _numeric_row(
                    column,
                    reference_series,
                    current_series,
                    seed=seed,
                    bootstrap=bootstrap,
                    bootstrap_subsample=bootstrap_subsample,
                    min_finite=min_finite,
                )
            )
        elif reference_kind != "numeric" and current_kind != "numeric":
            rows.append(
                _categorical_row(
                    column,
                    reference_series,
                    current_series,
                    seed=seed,
                    bootstrap=bootstrap,
                    bootstrap_subsample=bootstrap_subsample,
                    mc_reps=mc_reps,
                )
            )
        else:
            row = _base_row(
                column,
                "type_mismatch",
                "type_mismatch",
                n_reference=int(len(reference_series)),
                n_current=int(len(current_series)),
            )
            row["kinds"] = {
                "reference": reference_kind,
                "current": current_kind,
            }
            rows.append(row)

    rows.sort(key=lambda row: row["column"])
    raw_p_values = [row["raw_p"] for row in rows]
    adjusted = bh_adjust(raw_p_values, method=method)
    for row, q_value in zip(rows, adjusted, strict=True):
        row["q_value"] = None if q_value is None else float(q_value)
        row["significant"] = bool(q_value is not None and q_value < alpha)
    family_size = sum(1 for value in raw_p_values if value is not None)

    return {
        "mode": "plaintext",
        "reference_rows": int(len(reference_sample)),
        "current_rows": int(len(current_sample)),
        "sampled": bool(reference_sampled or current_sampled),
        "correction": method,
        "alpha": float(alpha),
        "family_size": family_size,
        "thresholds": {
            "numeric": {
                "psi_moderate": PSI_MODERATE,
                "psi_major": PSI_MAJOR,
                "cliffs_delta_small": CLIFFS_SMALL,
                "cliffs_delta_medium": CLIFFS_MEDIUM,
            },
            "categorical": {
                "cramers_v_small": CRAMERS_SMALL,
                "cramers_v_medium": CRAMERS_MEDIUM,
                "total_variation_small": TV_SMALL,
                "total_variation_medium": TV_MEDIUM,
            },
        },
        "features": rows,
        "scope": (
            "sampled rows; per-feature marginal comparison against the declared "
            "reference; PSI bins from reference deciles; family = testable features in "
            "this pair"
        ),
        "caveats": [
            "A non-significant test is not evidence that two distributions are equal; "
            "equivalence requires explicit bounds (e.g. TOST).",
            "Flags combine pre-registered effect-size thresholds with bootstrap CIs "
            "(Cliff's delta, Cramér's V, total variation); PSI uses its thresholds "
            "without a CI and is descriptive.",
            "Chi-square uses a Monte Carlo p-value when any expected count is below 5; "
            "permutation-free simulation is deterministic given the seed.",
        ],
        "provenance": {
            "generated_at": _now(),
            "seed": int(seed),
            "max_rows": max_rows,
            "max_columns": int(max_columns),
            "features_truncated": bool(truncated),
            "bootstrap": int(bootstrap),
            "bootstrap_subsample": int(bootstrap_subsample),
            "mc_reps": int(mc_reps),
            "min_finite": int(min_finite),
            "psi_bins": 10,
            "psi_bins_from": "reference",
            "correction": method,
            "alpha": float(alpha),
            "mode": "plaintext",
        },
    }
