"""Plaintext EDA payloads and FHE-readiness warnings.

Two things happen here, both on the **client side** of the FHE boundary and both entirely
in plaintext:

* :func:`eda_payload` assembles the development-time diagnostic payload from
  :mod:`api.eda` and :mod:`api.preprocessing` in the shape the Markdown/LaTeX report
  renderer consumes. Tiers exist because the expensive blocks (Little's MCAR,
  Anderson–Darling, effect sizes, half-sample stability) are worth running on purpose,
  not on every UI refresh.
* :func:`fhe_warnings` adds the FHE-specific advice SKSurrogate has no need for:
  categorical cardinality inflates the one-hot feature width (and therefore the
  accumulator bit-width a circuit needs), unclipped outliers destroy uniform
  quantisation resolution, and a missing or undersized calibration partition is the most
  common cause of silent overflow at inference time.

Neither function loads `concrete`: they reason about the *data*, not the circuit. The
measured circuit numbers come from compilation (:mod:`hesurrogate.compiler.stage`).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from . import eda, preprocessing

__all__ = ["associations", "eda_payload", "fhe_warnings"]

#: Feature-width ceiling before one-hot encoding stops being a reasonable FHE input.
ONEHOT_WIDTH_WARNING = 64

#: Calibration rows below this are too few to bound an inputset faithfully.
MIN_CALIBRATION_ROWS = 30


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _numeric(frame: pd.DataFrame, *, target, ignored) -> list[str]:
    return [
        column
        for column in frame.columns
        if column != target and column not in ignored and _is_numeric(frame[column])
    ]


def associations(
    frame: pd.DataFrame,
    *,
    target=None,
    ignored=None,
    max_rows: int = 5000,
    max_pairs: int = 40,
    random_state: int = 0,
) -> dict[str, Any]:
    """Numeric feature associations: pairwise Pearson/Spearman and target association.

    Categorical columns are reported separately by their cardinality, because a
    correlation coefficient on an arbitrary label encoding is not a measurement. Every
    number here is descriptive; the report says so.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("frame must contain at least one row")
    ignored = set(ignored or [])
    sample = frame
    sampled = False
    if max_rows and len(frame) > max_rows:
        sample = frame.sample(max_rows, random_state=random_state)
        sampled = True
    numeric = _numeric(sample, target=target, ignored=ignored)

    pairs = []
    pairs_truncated = False
    if len(numeric) > 1:
        matrix = sample[numeric].apply(pd.to_numeric, errors="coerce")
        pearson = matrix.corr(method="pearson")
        spearman = matrix.corr(method="spearman")
        for index, left in enumerate(numeric):
            for right in numeric[index + 1 :]:
                if len(pairs) >= max_pairs:
                    pairs_truncated = True
                    break
                value = pearson.loc[left, right]
                pairs.append(
                    {
                        "left": left,
                        "right": right,
                        "pearson": None if pd.isna(value) else float(value),
                        "spearman": None
                        if pd.isna(spearman.loc[left, right])
                        else float(spearman.loc[left, right]),
                    }
                )
        pairs.sort(key=lambda item: -abs(item["pearson"] or 0.0))

    target_links = []
    if target is not None and target in sample.columns:
        for column in numeric:
            values = pd.to_numeric(sample[column], errors="coerce")
            target_values = sample[target]
            if _is_numeric(target_values):
                pair = pd.concat(
                    [values, pd.to_numeric(target_values, errors="coerce")], axis=1
                ).dropna()
                if (
                    len(pair) >= 3
                    and pair.iloc[:, 0].nunique() > 1
                    and pair.iloc[:, 1].nunique() > 1
                ):
                    target_links.append(
                        {
                            "column": column,
                            "measure": "pearson",
                            "value": float(pair.corr(method="pearson").iloc[0, 1]),
                            "rows": int(len(pair)),
                        }
                    )
            else:
                # Ratio of between-group to total variance (eta squared), not a
                # point-biserial r: it stays defined for more than two labels.
                grouped = pd.DataFrame(
                    {"x": values, "group": target_values.astype("string")}
                ).dropna()
                if len(grouped) >= 3 and grouped["x"].nunique() > 1:
                    overall = grouped["x"]
                    between = grouped.groupby("group")["x"].agg(["mean", "count"])
                    grand = float(overall.mean())
                    total_ss = float(((overall - grand) ** 2).sum())
                    between_ss = float((between["count"] * (between["mean"] - grand) ** 2).sum())
                    target_links.append(
                        {
                            "column": column,
                            "measure": "eta_squared",
                            "value": None if total_ss <= 0 else between_ss / total_ss,
                            "rows": int(len(grouped)),
                        }
                    )
        target_links.sort(key=lambda item: -abs(item["value"] or 0.0))

    categorical = []
    for column in sample.columns:
        if column == target or column in ignored or _is_numeric(sample[column]):
            continue
        series = sample[column]
        categorical.append(
            {
                "column": column,
                "unique": int(series.nunique(dropna=True)),
                "missing_pct": float(series.isna().mean()),
            }
        )

    return {
        "scope": "descriptive; correlations are not effects and not causal claims",
        "sampled": sampled,
        "rows": int(len(sample)),
        "numeric_pairs": pairs,
        "numeric_pairs_truncated": pairs_truncated,
        "target": target_links,
        "categorical": categorical,
    }


def _deduced_types(frame: pd.DataFrame) -> dict[str, str]:
    """A coarse type per column, for the missingness table's ``deduced_type`` column."""
    types = {}
    for column in frame.columns:
        series = frame[column]
        if _is_numeric(series):
            types[column] = "numeric"
        elif pd.api.types.is_bool_dtype(series):
            types[column] = "boolean"
        elif series.nunique(dropna=True) <= max(20, int(0.05 * len(series))):
            types[column] = "categorical"
        else:
            types[column] = "text"
    return types


def eda_payload(
    frame: pd.DataFrame,
    *,
    task_name: str,
    partition: str,
    target: str | None,
    ignored=(),
    tier: int = 2,
    max_rows: int = 5000,
    random_state: int = 0,
) -> dict[str, Any]:
    """Compose the EDA payload the Markdown/LaTeX renderer consumes.

    Args:
        frame: The partition, already loaded in plaintext.
        task_name, partition: Identifiers echoed into the report header.
        target: Target column, or ``None`` for target-free profiling.
        ignored: Columns excluded from feature diagnostics (identifiers, leaks).
        tier: ``1`` = missingness/composition/associations, ``2`` = adds quality flags,
            type audit, missingness mechanism and Anderson–Darling, ``3`` = adds effect
            sizes and half-sample stability.
        max_rows: Row cap for the expensive blocks (the payload records that it sampled).
        random_state: Seed for every sampling decision, so a report is reproducible.

    Returns:
        A JSON-safe payload; ``tiers_run`` names which blocks actually ran.
    """
    if target is not None and target not in frame.columns:
        raise ValueError(f"target column {target!r} is not in the partition")
    tier = max(1, min(int(tier), 3))
    ignored = set(ignored or [])
    types = _deduced_types(frame)
    payload: dict[str, Any] = {
        "task_name": task_name,
        "partition": partition,
        "target": target,
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "ignored_columns": sorted(ignored),
        "sampled_rows": int(min(len(frame), max_rows)) if max_rows else int(len(frame)),
        "row_limit": max_rows,
        "feature_limit": 100,
        "row_sampling": {"method": "head" if max_rows and len(frame) > max_rows else "full"},
        "generated_at": _now(),
        "mode": "plaintext",
        "tiers_run": [1],
        "missing": preprocessing.missing_overview(
            frame, target=target, ignored=ignored, deduced_types=types
        ),
        "target_composition": (
            preprocessing.target_balance(frame, target=target)
            if target is not None
            else {"reason": "no target"}
        ),
        "associations": associations(
            frame, target=target, ignored=ignored, max_rows=max_rows, random_state=random_state
        ),
    }
    if tier >= 2:
        payload["tiers_run"].append(2)
        payload["quality_flags"] = eda.quality_flags(
            frame,
            target=target,
            ignored=ignored,
            target_associations=payload["associations"]["target"],
            max_rows=max_rows,
            random_state=random_state,
        )
        payload["type_audit"] = eda.semantic_audit(
            frame, target=target, ignored=ignored, max_rows=max_rows, random_state=random_state
        )
        payload["missing_mechanism"] = eda.missing_mechanism(
            frame, target=target, ignored=ignored, max_rows=max_rows, random_state=random_state
        )
        payload["formal_tests"] = eda.formal_tests(
            frame, target=target, ignored=ignored, max_rows=max_rows
        )
    if tier >= 3:
        payload["tiers_run"].append(3)
        payload["effect_sizes"] = eda.effect_sizes(
            frame, target=target, ignored=ignored, max_rows=max_rows, random_state=random_state
        )
        payload["stability"] = eda.stability(
            frame,
            target=target,
            ignored=ignored,
            max_rows=max_rows,
            random_state=random_state,
        )
    return payload


def fhe_warnings(
    frame: pd.DataFrame,
    *,
    target: str | None,
    ignored=(),
    partitions: dict[str, dict[str, Any]] | None = None,
    onehot_width_limit: int = ONEHOT_WIDTH_WARNING,
    min_calibration_rows: int = MIN_CALIBRATION_ROWS,
) -> list[dict[str, Any]]:
    """FHE-specific pre-flight advice, always advisory (``blocking: False``).

    Three failure modes this catches before a search wastes a compile:

    * **one-hot width** — a categorical with ``k`` levels becomes ``k`` input neurons;
      the wider the input vector, the wider the accumulator a tree/MLP circuit needs.
    * **quantisation resolution** — uniform ``n_bits`` quantisation maps a column's
      ``[min, max]`` onto ``2**n_bits`` levels, so a single extreme observation can make
      every ordinary value share one bucket.
    * **calibration coverage** — the inputset that fixes the circuit's bounds is the
      calibration partition; without one (or with a tiny one) the bounds are guesswork.
    """
    warnings: list[dict[str, Any]] = []
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    ignored = set(ignored or [])
    features = [column for column in frame.columns if column != target and column not in ignored]

    wide = []
    estimated_width = 0
    for column in features:
        series = frame[column]
        if _is_numeric(series) or pd.api.types.is_bool_dtype(series):
            estimated_width += 1
            continue
        levels = int(series.nunique(dropna=True))
        estimated_width += max(1, levels)
        if levels > onehot_width_limit:
            wide.append({"column": column, "levels": levels})
    if wide:
        warnings.append(
            {
                "code": "high_cardinality_categorical",
                "severity": "warning",
                "blocking": False,
                "message": (
                    f"{len(wide)} categorical column(s) encode to more than "
                    f"{onehot_width_limit} one-hot columns each; the input vector becomes "
                    f"~{estimated_width} wide, which widens the accumulator a circuit needs. "
                    "Group rare levels or drop the column before searching."
                ),
                "columns": [entry["column"] for entry in wide],
                "estimated_input_width": estimated_width,
            }
        )

    extreme = []
    for column in features:
        series = frame[column]
        if not _is_numeric(series):
            continue
        values = pd.to_numeric(series, errors="coerce").dropna()
        if len(values) < 8:
            continue
        low, high = float(values.min()), float(values.max())
        span = high - low
        if span <= 0:
            continue
        iqr = float(values.quantile(0.75) - values.quantile(0.25))
        # Resolution fraction: the share of the column's range that one 4-bit level
        # covers. Above ~6% an ordinary observation shares a bucket with its neighbours.
        resolution = span / 16.0
        if iqr > 0 and resolution / iqr > 1.5:
            extreme.append(
                {
                    "column": column,
                    "min": low,
                    "max": high,
                    "iqr": iqr,
                    "level_width_at_4_bits": resolution,
                }
            )
    if extreme:
        warnings.append(
            {
                "code": "extreme_outliers_vs_quantisation",
                "severity": "warning",
                "blocking": False,
                "message": (
                    "A few extreme values stretch a column's range, so uniform "
                    "quantisation spends most of its levels on the tails. Clip or "
                    "winsorise these columns, or the circuit's resolution collapses "
                    "for ordinary rows."
                ),
                "columns": [entry["column"] for entry in extreme],
            }
        )

    partitions = partitions or {}
    calibration = partitions.get("calibration")
    if not calibration:
        warnings.append(
            {
                "code": "no_calibration_partition",
                "severity": "warning",
                "blocking": False,
                "message": (
                    "There is no calibration partition, so compilation will fall back to "
                    "another split. The calibration inputset fixes the circuit's bounds — "
                    "a default that is not representative produces silent overflow."
                ),
            }
        )
    elif int(calibration.get("rows") or 0) < min_calibration_rows:
        warnings.append(
            {
                "code": "undersized_calibration_partition",
                "severity": "warning",
                "blocking": False,
                "message": (
                    f"The calibration partition holds {calibration.get('rows')} row(s); "
                    f"fewer than {min_calibration_rows} cannot bound the inputset "
                    "faithfully. Add rows or expect quantisation artefacts."
                ),
                "rows": int(calibration.get("rows") or 0),
            }
        )
    if target is None:
        warnings.append(
            {
                "code": "no_target_configured",
                "severity": "info",
                "blocking": False,
                "message": (
                    "No target column is configured for this task, so target-dependent "
                    "advice (label composition, leakage hints) is skipped."
                ),
            }
        )
    return warnings
