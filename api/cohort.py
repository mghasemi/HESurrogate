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
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .eda import _cliffs_delta, _psi, _sample

__all__ = ["bh_adjust", "compare_many", "compare_marginal", "schema_comparison"]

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
    r"""Structural, data-free comparison of $K \ge 1$ datasets.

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
    r"""Pearson chi-square statistic with a Monte Carlo p-value for a $K \times L$ table.

    Each replicate draws row $0, \dots, K-2$ by multivariate hypergeometric sampling
    against the remaining column totals and gives the residual to the last row, which
    is the exact permutation distribution of the row-label layout.
    """
    counts = np.asarray(table, dtype=np.int64)
    row_totals = counts.sum(axis=1)
    column_totals = counts.sum(axis=0)
    total = int(column_totals.sum())
    expected = np.outer(row_totals.astype(float), column_totals.astype(float)) / total
    observed = float(np.sum((counts - expected) ** 2 / expected))
    exceed = 0
    for _ in range(reps):
        remaining = column_totals.copy()
        simulated_rows = []
        for row_total in row_totals[:-1]:
            draw = rng.multivariate_hypergeometric(remaining, int(row_total))
            remaining = remaining - draw
            simulated_rows.append(draw.astype(float))
        simulated_rows.append(remaining.astype(float))
        simulated = np.vstack(simulated_rows)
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


def _validate_compare_options(
    *,
    alpha: float,
    correction: str,
    max_rows: int | None,
    max_columns: int,
    bootstrap: int,
    mc_reps: int,
    min_finite: int,
) -> str:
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
    return method


def _thresholds_payload() -> dict[str, dict[str, float]]:
    return {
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
    }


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
    method = _validate_compare_options(
        alpha=alpha,
        correction=correction,
        max_rows=max_rows,
        max_columns=max_columns,
        bootstrap=bootstrap,
        mc_reps=mc_reps,
        min_finite=min_finite,
    )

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
        "thresholds": _thresholds_payload(),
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


# --- multi-dataset comparison (:func:`compare_many`) ---------------------------------


def _omnibus_base_row(column: str) -> dict[str, Any]:
    return {
        "column": column,
        "kind": None,
        "test": None,
        "p_method": None,
        "statistic": None,
        "df": None,
        "raw_p": None,
        "q_value": None,
        "significant": False,
        "effect": None,
        "effect_measure": None,
        "min_expected": None,
        "levels": None,
        "n_datasets": 0,
        "reason": None,
        "per_dataset": {},
    }


def _omnibus_row(
    column: str,
    series_by_dataset: dict[str, pd.Series],
    names: list[str],
    *,
    seed: int,
    mc_reps: int,
    min_finite: int,
) -> dict[str, Any]:
    """One omnibus test across the datasets that contain ``column``."""
    row = _omnibus_base_row(column)
    kinds = {name: _column_kind(series) for name, series in series_by_dataset.items()}
    kind_set = set(kinds.values())
    if "numeric" in kind_set and any(kind != "numeric" for kind in kind_set):
        row["kind"] = "type_mismatch"
        row["reason"] = "type_mismatch"
        row["kinds"] = {name: kinds[name] for name in names if name in kinds}
        row["n_datasets"] = len(series_by_dataset)
        return row

    if kind_set == {"numeric"}:
        groups: dict[str, np.ndarray] = {}
        per_dataset: dict[str, dict[str, Any]] = {}
        for name in names:
            if name not in series_by_dataset:
                continue
            finite = _finite_values(series_by_dataset[name])
            per_dataset[name] = {
                "n": int(finite.size),
                "mean": None if finite.size == 0 else float(np.mean(finite)),
                "median": None if finite.size == 0 else float(np.median(finite)),
            }
            if finite.size >= min_finite:
                groups[name] = finite
        row["kind"] = "numeric"
        row["per_dataset"] = per_dataset
        row["n_datasets"] = len(groups)
        if len(groups) < 2:
            row["reason"] = "too_few_finite_values"
            return row
        rows_total = sum(values.size for values in groups.values())
        try:
            statistic, p_value = stats.kruskal(*groups.values())
            statistic = float(statistic)
            p_value = float(p_value)
            if not np.isfinite(statistic) or not np.isfinite(p_value):
                statistic, p_value = 0.0, 1.0
        except ValueError:
            statistic, p_value = 0.0, 1.0
        group_count = len(groups)
        if rows_total > group_count:
            epsilon_squared = float(
                min(1.0, max(0.0, (statistic - group_count + 1) / (rows_total - group_count)))
            )
        else:
            epsilon_squared = 0.0
        row.update(
            {
                "test": "kruskal_wallis",
                "p_method": None,
                "statistic": statistic,
                "df": group_count - 1,
                "raw_p": p_value,
                "effect": epsilon_squared,
                "effect_measure": "epsilon_squared",
            }
        )
        return row

    row["kind"] = "categorical"
    encoded = {
        name: series_by_dataset[name].astype("string").fillna("<missing>")
        for name in names
        if name in series_by_dataset
    }
    count_maps = {name: series.value_counts() for name, series in encoded.items()}
    union_levels = set().union(*(set(count_map.index) for count_map in count_maps.values()))
    levels = sorted(union_levels, key=str)
    n_levels = len(levels)
    row["levels"] = n_levels
    row["n_datasets"] = len(encoded)
    row["per_dataset"] = {
        name: {"n": int(count_map.sum()), "levels": int(len(count_map))}
        for name, count_map in count_maps.items()
    }
    if n_levels < 2:
        row["reason"] = "insufficient_levels"
        return row
    if n_levels > MAX_CATEGORICAL_LEVELS:
        row["reason"] = "too_many_levels"
        return row

    table = np.array(
        [
            [float(count_maps[name].get(level, 0)) for level in levels]
            for name in names
            if name in encoded
        ],
        dtype=float,
    )
    total = float(table.sum())
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    min_expected = float(expected.min())
    rng = _column_rng(seed, column)
    if min_expected < MIN_EXPECTED:
        chi2, p_value = _monte_carlo_chi_square(table, rng, mc_reps)
        p_method = "monte_carlo"
    else:
        chi2_raw, p_raw, _, _ = stats.chi2_contingency(table, correction=False)
        chi2, p_value = float(chi2_raw), float(p_raw)
        p_method = "chi_square"
    rows_k, cols_l = table.shape
    cramers_v = (
        float(np.sqrt(chi2 / (total * min(rows_k - 1, cols_l - 1)))) if total > 0 else None
    )
    row.update(
        {
            "test": "chi_square",
            "p_method": p_method,
            "statistic": chi2,
            "df": int((rows_k - 1) * (cols_l - 1)),
            "raw_p": p_value,
            "effect": cramers_v,
            "effect_measure": "cramers_v",
            "min_expected": min_expected,
        }
    )
    return row


def _pair_effect(row: dict[str, Any]) -> tuple[float, str] | None:
    """Comparable magnitude for the consolidated per-feature summary."""
    if row["kind"] == "numeric":
        delta = row.get("cliffs_delta")
        return None if delta is None else (abs(float(delta)), "abs_cliffs_delta")
    if row["kind"] == "categorical":
        candidates: list[tuple[float, str]] = []
        if row.get("total_variation") is not None:
            candidates.append((abs(float(row["total_variation"])), "total_variation"))
        if row.get("cramers_v") is not None:
            candidates.append((abs(float(row["cramers_v"])), "cramers_v"))
        return max(candidates, key=lambda item: item[0]) if candidates else None
    return None


def compare_many(
    frames: Mapping[str, pd.DataFrame],
    *,
    reference: str | None = None,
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
    r"""$K$-dataset marginal comparison: omnibus tests, all pairs and a summary matrix.

    Builds on :func:`compare_marginal`:

    * per-feature omnibus tests across the datasets containing the feature
      (Kruskal–Wallis for numeric, chi-square homogeneity for categorical, with the
      same Monte Carlo small-expected-count guard), corrected as one omnibus family;
    * every unordered pair, ordered so the declared cohort reference is the baseline
      when present and otherwise the earlier dataset in declaration order; PSI bins
      come from that pair's reference;
    * a **single** Benjamini–Hochberg (or Holm) correction over the full
      feature×pair family (the locked multiplicity rule), with ``raw_p``/``q_value``
      retained on every row;
    * a $K \times K$ symmetric matrix of flagged/significant feature counts and one
      consolidated row per feature with its worst-pair effect and omnibus result.

    Args:
        frames: Mapping of at least two dataset names to non-empty DataFrames.
        reference: Cohort baseline name; defaults to the first dataset.
        features: Explicit columns (absent columns reported per pair/omnibus);
            ``None`` discovers common columns per pair and columns present in at
            least two datasets for the omnibus.
        target, ignored, max_rows, max_columns, seed, alpha, correction, bootstrap,
        bootstrap_subsample, mc_reps, min_finite: As in :func:`compare_marginal`.

    Returns:
        A JSON-safe payload with ``omnibus``, ``pairwise`` (``pairs`` + ``matrix``),
        consolidated ``features``, flat ``flags`` entries, both family sizes and
        provenance.

    Raises:
        TypeError: if ``frames`` is not a mapping or a value is not a DataFrame.
        ValueError: for fewer than two datasets, an unknown reference, a target
            absent from every dataset, or invalid comparison options.
    """
    validated = _validate_frames(frames)
    names = list(validated)
    if len(names) < 2:
        raise ValueError("compare_many requires at least two datasets")
    if reference is None:
        reference = names[0]
    if reference not in validated:
        raise ValueError(f"reference {reference!r} is not one of the datasets {names}")
    method = _validate_compare_options(
        alpha=alpha,
        correction=correction,
        max_rows=max_rows,
        max_columns=max_columns,
        bootstrap=bootstrap,
        mc_reps=mc_reps,
        min_finite=min_finite,
    )
    column_names = {
        name: {str(column): column for column in frame.columns}
        for name, frame in validated.items()
    }
    if target is not None:
        target_name = str(target)
        if not any(target_name in columns for columns in column_names.values()):
            raise ValueError(f"target column {target!r} is not present in any dataset")
    else:
        target_name = None
    ignored_list = [str(column) for column in ignored]
    ignored_names = set(ignored_list)
    explicit_features = None if features is None else [str(column) for column in features]

    # --- pairwise comparisons, corrected across the full feature x pair family ---
    pairs_payload: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            pair_reference = reference if reference in (left_name, right_name) else left_name
            pair_current = right_name if pair_reference == left_name else left_name
            pair_payload = compare_marginal(
                validated[pair_reference],
                validated[pair_current],
                features=explicit_features,
                target=target_name,
                ignored=ignored_list,
                max_rows=max_rows,
                max_columns=max_columns,
                seed=seed,
                alpha=alpha,
                correction="none",
                bootstrap=bootstrap,
                bootstrap_subsample=bootstrap_subsample,
                mc_reps=mc_reps,
                min_finite=min_finite,
            )
            rows = pair_payload["features"]
            pair_rows.extend(rows)
            pairs_payload.append(
                {
                    "reference": pair_reference,
                    "current": pair_current,
                    "family_size": pair_payload["family_size"],
                    "sampled": pair_payload["sampled"],
                    "features_truncated": pair_payload["provenance"]["features_truncated"],
                    "features": rows,
                }
            )
    raw_values = [row["raw_p"] for row in pair_rows]
    adjusted = bh_adjust(raw_values, method=method)
    family_size = sum(1 for value in raw_values if value is not None)
    for row, q_value in zip(pair_rows, adjusted, strict=True):
        row["q_value"] = None if q_value is None else float(q_value)
        row["significant"] = bool(q_value is not None and q_value < alpha)

    pair_summaries: dict[frozenset[str], dict[str, int]] = {}
    for entry in pairs_payload:
        rows = entry["features"]
        pair_summaries[frozenset((entry["reference"], entry["current"]))] = {
            "flagged_features": sum(1 for row in rows if row["flagged"]),
            "significant_features": sum(1 for row in rows if row["significant"]),
            "tested_features": sum(1 for row in rows if row["raw_p"] is not None),
        }
    matrix = []
    for name in names:
        cells = []
        for other in names:
            if name == other:
                cells.append(
                    {
                        "dataset": other,
                        "flagged_features": 0,
                        "significant_features": 0,
                        "tested_features": 0,
                        "self": True,
                    }
                )
            else:
                cells.append(
                    {
                        "dataset": other,
                        **pair_summaries[frozenset((name, other))],
                        "self": False,
                    }
                )
        matrix.append({"dataset": name, "cells": cells})

    # --- omnibus tests ---
    if explicit_features is not None:
        candidates = sorted(dict.fromkeys(explicit_features))
        omnibus_truncated = False
    else:
        present_counts: Counter[str] = Counter()
        for name in names:
            for column in column_names[name]:
                if column != target_name and column not in ignored_names:
                    present_counts[column] += 1
        candidates = sorted(
            column for column, count in present_counts.items() if count >= 2
        )
        omnibus_truncated = len(candidates) > max_columns
        candidates = candidates[:max_columns]

    samples: dict[str, pd.DataFrame] = {}
    sampled_any = False
    for name in names:
        sample_frame, was_sampled = _sample(validated[name], max_rows, seed)
        samples[name] = sample_frame
        sampled_any = sampled_any or was_sampled
    omnibus_rows: list[dict[str, Any]] = []
    for column in candidates:
        series_by_dataset = {
            name: samples[name][column_names[name][column]]
            for name in names
            if column in column_names[name]
        }
        if len(series_by_dataset) < 2:
            row = _omnibus_base_row(column)
            row["reason"] = "missing_column"
            row["n_datasets"] = len(series_by_dataset)
            omnibus_rows.append(row)
            continue
        omnibus_rows.append(
            _omnibus_row(
                column,
                series_by_dataset,
                names,
                seed=seed,
                mc_reps=mc_reps,
                min_finite=min_finite,
            )
        )
    omnibus_raw = [row["raw_p"] for row in omnibus_rows]
    omnibus_adjusted = bh_adjust(omnibus_raw, method=method)
    for row, q_value in zip(omnibus_rows, omnibus_adjusted, strict=True):
        row["q_value"] = None if q_value is None else float(q_value)
        row["significant"] = bool(q_value is not None and q_value < alpha)
    omnibus_family_size = sum(1 for value in omnibus_raw if value is not None)

    # --- consolidated per-feature rows and flat flag entries ---
    rows_by_column: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for entry in pairs_payload:
        for row in entry["features"]:
            rows_by_column.setdefault(row["column"], []).append(
                (entry["reference"], entry["current"], row)
            )
    omnibus_by_column = {row["column"]: row for row in omnibus_rows}
    feature_columns = sorted(set(rows_by_column) | set(omnibus_by_column))
    consolidated: list[dict[str, Any]] = []
    flags_entries: list[dict[str, Any]] = []
    for column in feature_columns:
        row_items = rows_by_column.get(column, [])
        tested = [item for item in row_items if item[2]["raw_p"] is not None]
        raw_list = [item[2]["raw_p"] for item in tested]
        q_list = [item[2]["q_value"] for item in tested if item[2]["q_value"] is not None]
        flagged_rows = [item for item in row_items if item[2]["flagged"]]
        flags_union = sorted({flag for item in row_items for flag in item[2]["flags"]})
        best_effect: float | None = None
        best_measure: str | None = None
        best_pair: list[str] | None = None
        for pair_ref, pair_current, pair_row in row_items:
            candidate = _pair_effect(pair_row)
            if candidate is None:
                continue
            value, measure = candidate
            if best_effect is None or value > best_effect:
                best_effect = float(value)
                best_measure = measure
                best_pair = [pair_ref, pair_current]
        omnibus = omnibus_by_column.get(column)
        kind = None
        for _, _, pair_row in row_items:
            if pair_row["kind"] is not None and pair_row["kind"] != "type_mismatch":
                kind = pair_row["kind"]
                break
        if kind is None and omnibus is not None:
            kind = omnibus["kind"]
        if kind is None and row_items:
            kind = row_items[0][2]["kind"]
        reason = None
        if not tested:
            reasons = [item[2]["reason"] for item in row_items if item[2]["reason"]]
            if reasons:
                reason = reasons[0]
            elif omnibus is not None:
                reason = omnibus["reason"]
        consolidated.append(
            {
                "column": column,
                "kind": kind,
                "n_datasets_present": sum(
                    1 for name in names if column in column_names[name]
                ),
                "pairwise_tested": len(tested),
                "min_raw_p": min(raw_list) if raw_list else None,
                "min_q_value": min(q_list) if q_list else None,
                "significant_pairs": sum(1 for item in tested if item[2]["significant"]),
                "flagged_pairs": len(flagged_rows),
                "flagged": bool(flagged_rows),
                "flags": flags_union,
                "max_effect": best_effect,
                "max_effect_measure": best_measure,
                "max_effect_pair": best_pair,
                "omnibus_test": None if omnibus is None else omnibus["test"],
                "omnibus_raw_p": None if omnibus is None else omnibus["raw_p"],
                "omnibus_q_value": None if omnibus is None else omnibus["q_value"],
                "omnibus_significant": bool(omnibus["significant"])
                if omnibus is not None
                else False,
                "omnibus_effect": None if omnibus is None else omnibus["effect"],
                "reason": reason,
            }
        )
        for pair_ref, pair_current, pair_row in flagged_rows:
            flags_entries.append(
                {
                    "column": column,
                    "reference": pair_ref,
                    "current": pair_current,
                    "flags": list(pair_row["flags"]),
                }
            )
    flags_entries.sort(key=lambda item: (item["column"], item["reference"], item["current"]))

    return {
        "mode": "plaintext",
        "datasets": names,
        "reference": reference,
        "target": target_name,
        "correction": method,
        "alpha": float(alpha),
        "family_size": family_size,
        "omnibus_family_size": omnibus_family_size,
        "thresholds": _thresholds_payload(),
        "omnibus": omnibus_rows,
        "pairwise": {
            "family_size": family_size,
            "pairs": pairs_payload,
            "matrix": matrix,
        },
        "features": consolidated,
        "flags": flags_entries,
        "scope": (
            "sampled rows; per-feature omnibus tests across datasets containing the "
            "feature; all unordered pairs against the declared reference (or the "
            "earlier pair member); one BH/Holm family over all feature x pair tests"
        ),
        "caveats": [
            "A non-significant omnibus or pairwise test is not evidence of equality; "
            "equivalence requires explicit bounds (e.g. TOST).",
            "The omnibus and pairwise families are corrected separately; a feature can "
            "be significant omnibus-wide without any flagged pair (and vice versa).",
            "Pairwise PSI bins come from the declared reference when the pair contains "
            "it, otherwise from the earlier dataset in declaration order.",
        ],
        "provenance": {
            "generated_at": _now(),
            "seed": int(seed),
            "max_rows": max_rows,
            "max_columns": int(max_columns),
            "reference": reference,
            "datasets": names,
            "sampled": bool(
                sampled_any or any(entry["sampled"] for entry in pairs_payload)
            ),
            "features_truncated": bool(
                omnibus_truncated
                or any(entry["features_truncated"] for entry in pairs_payload)
            ),
            "bootstrap": int(bootstrap),
            "bootstrap_subsample": int(bootstrap_subsample),
            "mc_reps": int(mc_reps),
            "min_finite": int(min_finite),
            "correction": method,
            "alpha": float(alpha),
            "psi_bins": 10,
            "family_size": int(family_size),
            "omnibus_family_size": int(omnibus_family_size),
            "mode": "plaintext",
        },
    }
