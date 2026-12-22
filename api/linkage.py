"""Plaintext dataset linkage: key discovery and exact-join diagnostics.

Everything in this module runs on the **client side** of the FHE boundary, in plaintext:
linkage is a development-time EDA operation over identifiers and values, and nothing here
imports `concrete` or `torch`. No identifiers, keys or joined rows cross the FHE boundary;
payloads carry aggregate statistics and a bounded number of conflict examples.

Two public functions:

* :func:`discover_keys` — structural key discovery between a left and a right dataset:
  per-column primary-key statistics, exact composite-key candidates, directional
  inclusion dependencies (coverage, orphans, multiplicity, cardinality class) and
  renamed-column proposals combining name similarity with value-set overlap.
* :func:`exact_join` — diagnostics for an exact join on one or more key columns: match
  coverage and orphans on both sides, fan-out, shared-column conflict matrix with
  bounded examples, matched-vs-unmatched selection-bias check, and a leakage flag list.

Fuzzy/probabilistic record linkage is deliberately deferred (no blocking, comparators or
Fellegi–Sunter model here).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime, timezone
from difflib import SequenceMatcher
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from .cohort import compare_marginal

__all__ = ["discover_keys", "exact_join"]

_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_NAME_HINT = re.compile(
    r"(^|_)(id|uuid|guid|key|index|row|no|number)($|_)",
    re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[^a-z0-9]")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series)) and not pd.api.types.is_bool_dtype(series)


def _normalise_name(name: str) -> str:
    return _NON_ALNUM.sub("", str(name).lower())


def _name_similarity(left_name: str, right_name: str) -> float:
    left_normalised = _normalise_name(left_name)
    right_normalised = _normalise_name(right_name)
    if not left_normalised or not right_normalised:
        return 0.0
    return float(SequenceMatcher(None, left_normalised, right_normalised).ratio())


def _identifier_name(name: str) -> bool:
    snake = _CAMEL_BOUNDARY.sub(r"\1_\2", str(name))
    snake = _NON_ALNUM.sub("_", snake.lower())
    return bool(_NAME_HINT.search(snake))


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# --- key discovery -------------------------------------------------------------------


def _column_profile(frame: pd.DataFrame, max_value_scan: int) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    n_rows = int(len(frame))
    for column in frame.columns:
        name = str(column)
        series = frame[column]
        counts = series.value_counts(dropna=True)
        n_unique = int(len(counts))
        null_count = int(series.isna().sum())
        n_non_null = n_rows - null_count
        values = set(counts.index) if n_unique <= max_value_scan else None
        uniqueness_rate = float(n_unique / n_rows) if n_rows else 0.0
        profiles[name] = {
            "column": name,
            "rows": n_rows,
            "numeric": _is_numeric(series),
            "null_count": null_count,
            "null_rate": float(null_count / n_rows) if n_rows else 0.0,
            "n_unique": n_unique,
            "n_non_null": int(n_non_null),
            "uniqueness_rate": uniqueness_rate,
            "duplicate_rows": int(series.duplicated().sum()),
            "max_rows_per_key": int(counts.max()) if n_unique else 0,
            "mean_rows_per_key": float(n_non_null / n_unique) if n_unique else None,
            "exact_key": bool(null_count == 0 and n_unique == n_rows and n_rows > 0),
            "candidate": bool(null_count == 0 and uniqueness_rate >= 0.95),
            "values": values,
            "counts": counts,
        }
    return profiles


def _public_key_row(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "column": profile["column"],
        "rows": profile["rows"],
        "null_count": profile["null_count"],
        "null_rate": profile["null_rate"],
        "n_unique": profile["n_unique"],
        "uniqueness_rate": profile["uniqueness_rate"],
        "duplicate_rows": profile["duplicate_rows"],
        "max_rows_per_key": profile["max_rows_per_key"],
        "mean_rows_per_key": profile["mean_rows_per_key"],
        "exact_key": profile["exact_key"],
        "candidate": profile["candidate"],
    }


def _composite_candidates(
    frame: pd.DataFrame,
    profiles: dict[str, dict[str, Any]],
    columns: list[str],
    max_composite_columns: int,
) -> list[dict[str, Any]]:
    if any(profiles[column]["exact_key"] for column in columns):
        return []
    mapping = {str(column): column for column in frame.columns}
    eligible = [column for column in columns if profiles[column]["null_count"] == 0]
    eligible.sort(key=lambda column: (-profiles[column]["uniqueness_rate"], column))
    eligible = eligible[:max_composite_columns]
    results: list[dict[str, Any]] = []
    for left_column, right_column in combinations(eligible, 2):
        pair = sorted([left_column, right_column])
        subset = frame[[mapping[pair[0]], mapping[pair[1]]]]
        if len(frame) > 0 and len(subset.drop_duplicates()) == len(frame):
            results.append(
                {
                    "columns": pair,
                    "rows": int(len(frame)),
                    "n_unique": int(len(frame)),
                    "uniqueness_rate": 1.0,
                    "exact_key": True,
                }
            )
            if len(results) >= 5:
                break
    results.sort(key=lambda item: item["columns"])
    return results


def _inclusion_entry(
    child: dict[str, Any],
    parent: dict[str, Any],
    shared_distinct: int,
) -> dict[str, Any]:
    child_counts = child["counts"]
    parent_values = parent["values"]
    matched_rows = sum(
        int(count) for value, count in child_counts.items() if value in parent_values
    )
    child_non_null = int(child["n_non_null"])
    parent_non_null = int(parent["n_non_null"])
    coverage = float(matched_rows / child_non_null) if child_non_null else None
    orphan_rows = int(child_non_null - matched_rows)
    orphan_rate = float(orphan_rows / child_non_null) if child_non_null else None
    union = int(child["n_unique"]) + int(parent["n_unique"]) - int(shared_distinct)
    jaccard = float(shared_distinct / union) if union > 0 else None
    child_unique = child_non_null > 0 and int(child["n_unique"]) == child_non_null
    parent_unique = parent_non_null > 0 and int(parent["n_unique"]) == parent_non_null
    if child_unique and parent_unique:
        cardinality = "1:1"
    elif parent_unique:
        cardinality = "N:1"
    elif child_unique:
        cardinality = "1:N"
    else:
        cardinality = "M:N"
    return {
        "child_side": child["side"],
        "child_column": child["column"],
        "parent_side": parent["side"],
        "parent_column": parent["column"],
        "matched_rows": int(matched_rows),
        "child_non_null_rows": child_non_null,
        "child_null_count": int(child["null_count"]),
        "coverage": coverage,
        "orphan_rows": orphan_rows,
        "orphan_rate": orphan_rate,
        "n_distinct_child": int(child["n_unique"]),
        "n_distinct_parent": int(parent["n_unique"]),
        "overlap_distinct": int(shared_distinct),
        "jaccard": jaccard,
        "cardinality": cardinality,
        "child_exact_key": bool(child["exact_key"]),
        "parent_exact_key": bool(parent["exact_key"]),
        "child_max_rows_per_key": int(child["max_rows_per_key"]),
        "parent_max_rows_per_key": int(parent["max_rows_per_key"]),
    }


def discover_keys(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    columns: Iterable[str] | None = None,
    max_columns: int = 100,
    max_value_scan: int = 100_000,
    name_similarity_threshold: float = 0.6,
    value_overlap_threshold: float = 0.8,
    max_composite_columns: int = 10,
) -> dict[str, Any]:
    """Discover candidate key relationships between a left and a right dataset.

    Blocks:

    * ``primary_keys`` — per-side column statistics (nulls, distinct counts,
      uniqueness rate, multiplicity) with ``exact_key`` (null-free, all rows unique)
      and ``candidate`` (null-free, uniqueness at least 0.95) flags.
    * ``composite_keys`` — exact two-column keys when no single column is exact.
    * ``inclusion_dependencies`` — for every compatible column pair with shared values
      or a similar name, both directions (child → parent) with matched rows, coverage,
      orphans, distinct overlap, Jaccard and the multiplicity class
      (``child:parent``: ``1:1``, ``N:1``, ``1:N``, ``M:N``).
    * ``renamed_columns`` — proposals for differently named columns where the
      normalised name similarity is at least ``name_similarity_threshold`` or the
      value-set overlap (shared distinct / smaller distinct count) is at least
      ``value_overlap_threshold``, requiring at least one shared value.

    Args:
        left, right: Non-empty DataFrames.
        columns: Restrict discovery to these column names (must exist in at least one
            dataset).
        max_columns: Cap on scanned columns per side (sorted columns, recorded).
        max_value_scan: Distinct-value ceiling before a column's value set is skipped
            from inclusion/renamed analysis.
        name_similarity_threshold: ``[0, 1]`` threshold on ``SequenceMatcher`` ratio of
            normalised names.
        value_overlap_threshold: ``[0, 1]`` threshold on the value-overlap fraction.
        max_composite_columns: Candidate columns considered for composite-key pairs.

    Returns:
        A JSON-safe payload; client-side plaintext only, no row-level matching.

    Raises:
        TypeError: if either argument is not a DataFrame.
        ValueError: for an empty frame, an unknown requested column, or invalid
            thresholds/options.
    """
    for label, frame in (("left", left), ("right", right)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{label} must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{label} frame must contain at least one row")
    if max_columns <= 0:
        raise ValueError("max_columns must be positive")
    if max_value_scan < 1:
        raise ValueError("max_value_scan must be at least 1")
    if not 0.0 <= name_similarity_threshold <= 1.0:
        raise ValueError("name_similarity_threshold must be in [0, 1]")
    if not 0.0 <= value_overlap_threshold <= 1.0:
        raise ValueError("value_overlap_threshold must be in [0, 1]")
    if max_composite_columns < 2:
        raise ValueError("max_composite_columns must be at least 2")

    left_map = {str(column): column for column in left.columns}
    right_map = {str(column): column for column in right.columns}
    if columns is not None:
        requested = [str(column) for column in columns]
        unknown = [
            column
            for column in requested
            if column not in left_map and column not in right_map
        ]
        if unknown:
            raise ValueError(f"columns {unknown} are present in neither dataset")
        left_columns = sorted({column for column in requested if column in left_map})
        right_columns = sorted({column for column in requested if column in right_map})
        truncated = False
    else:
        left_columns = sorted(left_map)
        right_columns = sorted(right_map)
        truncated = len(left_columns) > max_columns or len(right_columns) > max_columns
        left_columns = left_columns[:max_columns]
        right_columns = right_columns[:max_columns]

    left_profiles = _column_profile(left, max_value_scan)
    right_profiles = _column_profile(right, max_value_scan)
    for profile in left_profiles.values():
        profile["side"] = "left"
    for profile in right_profiles.values():
        profile["side"] = "right"

    primary_keys = {
        "left": sorted(
            (_public_key_row(left_profiles[column]) for column in left_columns),
            key=lambda row: (-row["uniqueness_rate"], row["column"]),
        ),
        "right": sorted(
            (_public_key_row(right_profiles[column]) for column in right_columns),
            key=lambda row: (-row["uniqueness_rate"], row["column"]),
        ),
    }
    composite_keys = {
        "left": _composite_candidates(
            left, left_profiles, left_columns, max_composite_columns
        ),
        "right": _composite_candidates(
            right, right_profiles, right_columns, max_composite_columns
        ),
    }

    dependencies: list[dict[str, Any]] = []
    renamed: list[dict[str, Any]] = []
    skipped_value_pairs = 0
    for left_column in left_columns:
        left_profile = left_profiles[left_column]
        for right_column in right_columns:
            right_profile = right_profiles[right_column]
            if left_profile["numeric"] != right_profile["numeric"]:
                continue
            if left_profile["values"] is None or right_profile["values"] is None:
                skipped_value_pairs += 1
                continue
            shared = len(left_profile["values"] & right_profile["values"])
            name_similarity = _name_similarity(left_column, right_column)
            if shared == 0 and name_similarity < name_similarity_threshold:
                continue
            dependencies.append(_inclusion_entry(right_profile, left_profile, shared))
            dependencies.append(_inclusion_entry(left_profile, right_profile, shared))
            if left_column != right_column and shared > 0:
                smaller = min(
                    int(left_profile["n_unique"]), int(right_profile["n_unique"])
                )
                value_overlap = float(shared / smaller) if smaller > 0 else None
                if value_overlap is None:
                    continue
                name_hit = name_similarity >= name_similarity_threshold
                value_hit = value_overlap >= value_overlap_threshold
                if name_hit or value_hit:
                    union = (
                        int(left_profile["n_unique"])
                        + int(right_profile["n_unique"])
                        - shared
                    )
                    renamed.append(
                        {
                            "left_column": left_column,
                            "right_column": right_column,
                            "name_similarity": float(name_similarity),
                            "value_overlap": value_overlap,
                            "jaccard": float(shared / union) if union > 0 else None,
                            "shared_distinct": int(shared),
                            "reason": (
                                "name_and_overlap"
                                if (name_hit and value_hit)
                                else "similar_name"
                                if name_hit
                                else "value_overlap"
                            ),
                        }
                    )

    dependencies.sort(
        key=lambda entry: (
            -(entry["coverage"] if entry["coverage"] is not None else -1.0),
            -(entry["jaccard"] if entry["jaccard"] is not None else 0.0),
            entry["child_side"],
            entry["child_column"],
            entry["parent_side"],
            entry["parent_column"],
        )
    )
    renamed.sort(
        key=lambda entry: (
            -(entry["value_overlap"] if entry["value_overlap"] is not None else 0.0),
            -entry["name_similarity"],
            entry["left_column"],
            entry["right_column"],
        )
    )

    return {
        "mode": "plaintext",
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
        "columns": {
            "left": left_columns,
            "right": right_columns,
            "common": sorted(set(left_columns) & set(right_columns)),
            "only_left": sorted(set(left_columns) - set(right_columns)),
            "only_right": sorted(set(right_columns) - set(left_columns)),
            "truncated": bool(truncated),
        },
        "primary_keys": primary_keys,
        "composite_keys": composite_keys,
        "inclusion_dependencies": dependencies,
        "renamed_columns": renamed,
        "skipped_value_pairs": int(skipped_value_pairs),
        "scope": (
            "plaintext structural key discovery over non-null values; directional "
            "coverage/orphans and value overlap; no row-level link"
        ),
        "caveats": [
            "Inclusion dependencies are necessary, not sufficient, for a meaningful "
            "join: high coverage can arise from shared vocabularies (e.g. status "
            "codes) and must be paired with domain review.",
            "Renamed-column proposals require at least one shared value; a renamed key "
            "with disjoint values is reported only through name-similar columns in the "
            "inclusion-dependency table (coverage 0).",
            "Composite-key discovery checks two-column combinations only, and only when "
            "no single column is an exact key.",
        ],
        "provenance": {
            "generated_at": _now(),
            "max_columns": int(max_columns),
            "max_value_scan": int(max_value_scan),
            "name_similarity_threshold": float(name_similarity_threshold),
            "value_overlap_threshold": float(value_overlap_threshold),
            "max_composite_columns": int(max_composite_columns),
            "columns_truncated": bool(truncated),
            "mode": "plaintext",
        },
    }


# --- exact join diagnostics ----------------------------------------------------------


def _normalise_join_key(
    key: str | Iterable[str],
    frame: pd.DataFrame,
    label: str,
) -> tuple[list[str], dict[str, str]]:
    if isinstance(key, str):
        columns = [key]
    elif isinstance(key, Iterable):
        columns = [str(item) for item in key]
    else:
        raise TypeError(f"{label} key must be a column name or an iterable of names")
    if not columns:
        raise ValueError(f"{label} key must name at least one column")
    mapping = {str(column): column for column in frame.columns}
    missing = [column for column in columns if column not in mapping]
    if missing:
        raise ValueError(f"{label} key column(s) {missing} were not found")
    return columns, mapping


def _key_multiplicity(valid: pd.DataFrame, key_columns: list[str]) -> dict[str, Any]:
    rows = int(len(valid))
    if rows == 0:
        return {
            "n_unique_keys": 0,
            "duplicate_key_rows": 0,
            "keys_with_multiple_rows": 0,
            "max_rows_per_key": 0,
            "mean_rows_per_key": None,
            "key_unique": False,
        }
    counts = valid.groupby(key_columns, dropna=False).size()
    n_unique_keys = int(len(counts))
    duplicate_key_rows = int(rows - n_unique_keys)
    return {
        "n_unique_keys": n_unique_keys,
        "duplicate_key_rows": duplicate_key_rows,
        "keys_with_multiple_rows": int((counts > 1).sum()),
        "max_rows_per_key": int(counts.max()),
        "mean_rows_per_key": float(rows / n_unique_keys) if n_unique_keys else None,
        "key_unique": bool(duplicate_key_rows == 0),
    }


def _side_block(
    total_rows: int,
    matched_rows: int,
    null_key_rows: int,
    multiplicity: dict[str, Any],
) -> dict[str, Any]:
    unmatched_rows = int(total_rows - matched_rows)
    return {
        "rows": int(total_rows),
        "matched_rows": int(matched_rows),
        "unmatched_rows": unmatched_rows,
        "orphan_rows": unmatched_rows,
        "matched_rate": float(matched_rows / total_rows) if total_rows else 0.0,
        "null_key_rows": int(null_key_rows),
        "non_null_key_rows": int(total_rows - null_key_rows),
        "duplicate_key_rows": int(multiplicity["duplicate_key_rows"]),
        "keys_with_multiple_rows": int(multiplicity["keys_with_multiple_rows"]),
        "max_rows_per_key": int(multiplicity["max_rows_per_key"]),
        "mean_rows_per_key": multiplicity["mean_rows_per_key"],
        "key_unique": bool(multiplicity["key_unique"]),
        "n_unique_keys": int(multiplicity["n_unique_keys"]),
    }


def _key_dict(
    frame: pd.DataFrame,
    key_names: list[str],
    key_mapping: dict[str, str],
    position: int,
) -> dict[str, Any]:
    return {
        name: _json_value(frame[key_mapping[name]].iloc[position]) for name in key_names
    }


def _conflict_matrix(
    left_valid: pd.DataFrame,
    right_valid: pd.DataFrame,
    left_index: np.ndarray,
    right_index: np.ndarray,
    shared: list[tuple[str, str, str]],
    left_columns: list[str],
    right_columns: list[str],
    left_mapping: dict[str, str],
    right_mapping: dict[str, str],
    *,
    numeric_tolerance: float,
    max_examples: int,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    has_matches = len(left_index) > 0
    for name, left_column, right_column in shared:
        if has_matches:
            left_values = left_valid[left_column].to_numpy()[left_index]
            right_values = right_valid[right_column].to_numpy()[right_index]
            left_null = np.asarray(pd.isna(left_values), dtype=bool)
            right_null = np.asarray(pd.isna(right_values), dtype=bool)
        else:
            left_values = np.array([], dtype=object)
            right_values = np.array([], dtype=object)
            left_null = np.array([], dtype=bool)
            right_null = np.array([], dtype=bool)
        comparable = ~left_null & ~right_null
        comparable_rows = int(comparable.sum())
        both_null_rows = int((left_null & right_null).sum())
        null_mismatch_rows = int((left_null ^ right_null).sum())
        agree_rows = 0
        examples: list[dict[str, Any]] = []
        if comparable_rows:
            left_comparable = left_values[comparable]
            right_comparable = right_values[comparable]
            if _is_numeric(left_valid[left_column]) and _is_numeric(
                right_valid[right_column]
            ):
                left_numbers = np.asarray(left_comparable, dtype=float)
                right_numbers = np.asarray(right_comparable, dtype=float)
                if numeric_tolerance > 0:
                    equal = np.isclose(
                        left_numbers,
                        right_numbers,
                        atol=float(numeric_tolerance),
                        rtol=0.0,
                    )
                else:
                    equal = left_numbers == right_numbers
            else:
                equal = np.asarray(
                    [
                        left_value == right_value
                        for left_value, right_value in zip(
                            left_comparable, right_comparable, strict=True
                        )
                    ],
                    dtype=bool,
                )
            agree_rows = int(equal.sum())
            conflict_positions = np.flatnonzero(comparable)[~equal][:max_examples]
            for position in conflict_positions:
                left_position = int(left_index[position])
                right_position = int(right_index[position])
                examples.append(
                    {
                        "left_key": _key_dict(
                            left_valid, left_columns, left_mapping, left_position
                        ),
                        "right_key": _key_dict(
                            right_valid, right_columns, right_mapping, right_position
                        ),
                        "left_value": _json_value(left_values[position]),
                        "right_value": _json_value(right_values[position]),
                    }
                )
        conflict_rows = int(comparable_rows - agree_rows)
        entries.append(
            {
                "column": name,
                "comparable_rows": comparable_rows,
                "agree_rows": agree_rows,
                "conflict_rows": conflict_rows,
                "agree_rate": float(agree_rows / comparable_rows)
                if comparable_rows
                else None,
                "null_mismatch_rows": null_mismatch_rows,
                "both_null_rows": both_null_rows,
                "examples": examples,
            }
        )
    entries.sort(key=lambda entry: entry["column"])
    return entries


def _selection_bias_side(
    frame: pd.DataFrame,
    key_columns: list[str],
    matched_mask: np.ndarray,
    *,
    target: str | None,
    bootstrap: int,
    max_columns: int,
    seed: int,
) -> dict[str, Any]:
    matched_rows = int(matched_mask.sum())
    unmatched_rows = int(len(frame) - matched_rows)
    block: dict[str, Any] = {
        "matched_rows": matched_rows,
        "unmatched_rows": unmatched_rows,
        "features": [],
        "family_size": 0,
        "flagged_features": [],
        "reason": None,
    }
    if matched_rows == 0:
        block["reason"] = "no_matched_rows"
        return block
    if unmatched_rows == 0:
        block["reason"] = "no_unmatched_rows"
        return block
    excluded = set(key_columns)
    if target is not None:
        excluded.add(str(target))
    feature_columns = sorted(
        str(column)
        for column in frame.columns
        if str(column) not in excluded and _is_numeric(frame[column])
    )[:max_columns]
    if not feature_columns:
        block["reason"] = "no_numeric_features"
        return block
    matched_frame = frame.loc[matched_mask].reset_index(drop=True)
    unmatched_frame = frame.loc[~matched_mask].reset_index(drop=True)
    result = compare_marginal(
        matched_frame,
        unmatched_frame,
        features=feature_columns,
        target=None,
        seed=seed,
        correction="bh",
        bootstrap=bootstrap,
    )
    block["features"] = result["features"]
    block["family_size"] = result["family_size"]
    block["flagged_features"] = [
        row["column"] for row in result["features"] if row["flagged"]
    ]
    return block


def _leakage_block(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_key_columns: list[str],
    right_key_columns: list[str],
    target: str | None,
) -> dict[str, Any]:
    join_keys = [
        {"side": "left", "column": column, "reason": "join_key"}
        for column in left_key_columns
    ] + [
        {"side": "right", "column": column, "reason": "join_key"}
        for column in right_key_columns
    ]
    flagged: list[dict[str, Any]] = []
    target_name = None if target is None else str(target)

    def scan(frame: pd.DataFrame, side: str, key_columns: list[str]) -> None:
        mapping = {str(column): column for column in frame.columns}
        key_set = set(key_columns)
        target_column = mapping.get(target_name) if target_name is not None else None
        for name, column in mapping.items():
            if name in key_set:
                continue
            series = frame[column]
            if target_name is not None and name == target_name:
                flagged.append(
                    {
                        "side": side,
                        "column": name,
                        "reason": "target_column",
                        "evidence": {},
                    }
                )
                continue
            n_rows = int(len(series))
            null_count = int(series.isna().sum())
            n_unique = int(series.nunique(dropna=True))
            uniqueness = float(n_unique / n_rows) if n_rows else 0.0
            if (
                not _is_numeric(series)
                and null_count == 0
                and uniqueness >= 0.95
                and n_rows >= 2
            ):
                flagged.append(
                    {
                        "side": side,
                        "column": name,
                        "reason": "near_unique_identifier",
                        "evidence": {"uniqueness_rate": uniqueness},
                    }
                )
                continue
            if (
                _identifier_name(name)
                and null_count == 0
                and uniqueness >= 0.95
                and n_rows >= 2
            ):
                flagged.append(
                    {
                        "side": side,
                        "column": name,
                        "reason": "identifier_like_column",
                        "evidence": {"uniqueness_rate": uniqueness},
                    }
                )
                continue
            if target_column is None:
                continue
            target_series = frame[target_column]
            if _is_numeric(series) and _is_numeric(target_series):
                pair = pd.concat([series, target_series], axis=1).dropna()
                if (
                    len(pair) >= 3
                    and pair.iloc[:, 0].nunique() > 1
                    and pair.iloc[:, 1].nunique() > 1
                ):
                    correlation = pair.corr().iloc[0, 1]
                    if pd.notna(correlation) and abs(float(correlation)) >= 0.98:
                        flagged.append(
                            {
                                "side": side,
                                "column": name,
                                "reason": "near_perfect_target_correlation",
                                "evidence": {"abs_correlation": abs(float(correlation))},
                            }
                        )
            elif not _is_numeric(series) and not _is_numeric(target_series):
                pairs = frame[[column, target_column]].dropna()
                if (
                    len(pairs) > 0
                    and 2 <= pairs[column].nunique() <= 20
                    and pairs.groupby(column)[target_column].nunique().max() == 1
                ):
                    flagged.append(
                        {
                            "side": side,
                            "column": name,
                            "reason": "encodes_target",
                            "evidence": {"levels": int(pairs[column].nunique())},
                        }
                    )

    scan(left, "left", left_key_columns)
    scan(right, "right", right_key_columns)
    flagged.sort(key=lambda entry: (entry["side"], entry["column"], entry["reason"]))
    return {
        "target": target_name,
        "flagged": bool(flagged),
        "join_keys": join_keys,
        "flagged_columns": flagged,
    }


def exact_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_key: str | Iterable[str],
    right_key: str | Iterable[str],
    *,
    target: str | None = None,
    numeric_tolerance: float = 0.0,
    max_examples: int = 5,
    selection_bias_bootstrap: int = 50,
    max_bias_columns: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Diagnose an exact join between two datasets on one or more key columns.

    Rows with a null in any key column are excluded from matching and counted as
    ``null_key_rows``. Blocks:

    * ``left`` / ``right`` — matched/unmatched (orphan) rows, match rate, key nulls,
      duplicate-key rows, key uniqueness and multiplicity. ``cardinality`` is
      ``left:right``: ``1:1``, ``1:N`` (left key unique, right duplicated), ``N:1`` or
      ``M:N``.
    * ``fan_out`` — rows per matched left/right row (max and mean) and whether the
      matched subset is one-to-one.
    * ``conflict_matrix`` — one row per shared non-key column: comparable rows (both
      non-null), exact/near-exact agreement (``numeric_tolerance``), conflicts,
      agreement rate, null-mismatch rows, both-null rows and up to ``max_examples``
      conflict examples in deterministic match order.
    * ``selection_bias`` — per side, a :func:`api.cohort.compare_marginal` comparison
      of numeric non-key features between matched and unmatched rows (BH-corrected
      per side; ``bootstrap`` replicates).
    * ``leakage`` — join keys marked as non-features plus columns flagged as
      identifiers, target columns, near-perfect target correlations or target
      encoders.

    Args:
        left, right: Non-empty DataFrames.
        left_key, right_key: Column name or iterable of column names; both sides must
            name the same number of key columns (matched positionally).
        target: Optional target column for the leakage checks.
        numeric_tolerance: Absolute tolerance for numeric shared-column agreement
            (``0`` = exact equality).
        max_examples: Conflict examples kept per shared column.
        selection_bias_bootstrap: Bootstrap replicates passed to ``compare_marginal``.
        max_bias_columns: Cap on numeric features in the selection-bias check.
        seed: Seed for the selection-bias bootstrap.

    Returns:
        A JSON-safe payload computed client-side in plaintext; no joined rows are
        returned, only aggregate diagnostics and bounded conflict examples.

    Raises:
        TypeError: if ``left``/``right`` is not a DataFrame or a key is malformed.
        ValueError: for an empty frame, a missing key column, mismatched key arities,
            or invalid options.
    """
    for label, frame in (("left", left), ("right", right)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{label} must be a pandas DataFrame")
        if frame.empty:
            raise ValueError(f"{label} frame must contain at least one row")
    if numeric_tolerance < 0:
        raise ValueError("numeric_tolerance must be non-negative")
    if max_examples < 0:
        raise ValueError("max_examples must be non-negative")
    if selection_bias_bootstrap < 0:
        raise ValueError("selection_bias_bootstrap must be non-negative")
    if max_bias_columns <= 0:
        raise ValueError("max_bias_columns must be positive")
    left_columns, left_mapping = _normalise_join_key(left_key, left, "left")
    right_columns, right_mapping = _normalise_join_key(right_key, right, "right")
    if len(left_columns) != len(right_columns):
        raise ValueError("left_key and right_key must have the same number of columns")

    left_mask = np.ones(len(left), dtype=bool)
    for column in left_columns:
        left_mask &= left[left_mapping[column]].notna().to_numpy()
    right_mask = np.ones(len(right), dtype=bool)
    for column in right_columns:
        right_mask &= right[right_mapping[column]].notna().to_numpy()
    left_valid = left.loc[left_mask].reset_index(drop=True)
    right_valid = right.loc[right_mask].reset_index(drop=True)
    left_null_rows = int((~left_mask).sum())
    right_null_rows = int((~right_mask).sum())

    left_multiplicity = _key_multiplicity(
        left_valid, [left_mapping[column] for column in left_columns]
    )
    right_multiplicity = _key_multiplicity(
        right_valid, [right_mapping[column] for column in right_columns]
    )

    canonical = [f"__key_{index}__" for index in range(len(left_columns))]
    left_key_frame = pd.DataFrame(
        {
            canonical[index]: left_valid[left_mapping[column]].to_numpy()
            for index, column in enumerate(left_columns)
        }
    )
    left_key_frame["__left_row__"] = np.arange(len(left_valid))
    right_key_frame = pd.DataFrame(
        {
            canonical[index]: right_valid[right_mapping[column]].to_numpy()
            for index, column in enumerate(right_columns)
        }
    )
    right_key_frame["__right_row__"] = np.arange(len(right_valid))
    matches = left_key_frame.merge(right_key_frame, on=canonical, how="inner", sort=False)
    if len(matches):
        matches = matches.sort_values(
            ["__left_row__", "__right_row__"], kind="mergesort"
        ).reset_index(drop=True)
    joined_rows = int(len(matches))
    left_index = (
        matches["__left_row__"].to_numpy(dtype=int)
        if joined_rows
        else np.array([], dtype=int)
    )
    right_index = (
        matches["__right_row__"].to_numpy(dtype=int)
        if joined_rows
        else np.array([], dtype=int)
    )

    left_valid_positions = np.flatnonzero(left_mask)
    right_valid_positions = np.flatnonzero(right_mask)
    matched_left_valid = np.unique(left_index) if joined_rows else np.array([], dtype=int)
    matched_right_valid = (
        np.unique(right_index) if joined_rows else np.array([], dtype=int)
    )
    left_matched_mask = np.zeros(len(left), dtype=bool)
    if matched_left_valid.size:
        left_matched_mask[left_valid_positions[matched_left_valid]] = True
    right_matched_mask = np.zeros(len(right), dtype=bool)
    if matched_right_valid.size:
        right_matched_mask[right_valid_positions[matched_right_valid]] = True

    left_block = _side_block(
        len(left),
        int(matched_left_valid.size),
        left_null_rows,
        left_multiplicity,
    )
    right_block = _side_block(
        len(right),
        int(matched_right_valid.size),
        right_null_rows,
        right_multiplicity,
    )
    if left_multiplicity["key_unique"] and right_multiplicity["key_unique"]:
        cardinality = "1:1"
    elif left_multiplicity["key_unique"]:
        cardinality = "1:N"
    elif right_multiplicity["key_unique"]:
        cardinality = "N:1"
    else:
        cardinality = "M:N"

    if joined_rows:
        left_fan = pd.Series(left_index, dtype="int64").value_counts()
        right_fan = pd.Series(right_index, dtype="int64").value_counts()
        fan_out = {
            "max_right_rows_per_left_row": int(left_fan.max()),
            "mean_right_rows_per_left_row": float(left_fan.mean()),
            "max_left_rows_per_right_row": int(right_fan.max()),
            "mean_left_rows_per_right_row": float(right_fan.mean()),
            "one_to_one": bool(right_fan.max() == 1 and left_fan.max() == 1),
        }
    else:
        fan_out = {
            "max_right_rows_per_left_row": 0,
            "mean_right_rows_per_left_row": None,
            "max_left_rows_per_right_row": 0,
            "mean_left_rows_per_right_row": None,
            "one_to_one": False,
        }

    excluded_shared = set(left_columns) | set(right_columns)
    shared_entries = [
        (str(column), left_mapping[str(column)], right_mapping[str(column)])
        for column in left.columns
        if str(column) in right_mapping and str(column) not in excluded_shared
    ]
    shared_entries.sort(key=lambda item: item[0])
    shared_columns = [name for name, _, _ in shared_entries]
    conflict_matrix = _conflict_matrix(
        left_valid,
        right_valid,
        left_index,
        right_index,
        shared_entries,
        left_columns,
        right_columns,
        left_mapping,
        right_mapping,
        numeric_tolerance=float(numeric_tolerance),
        max_examples=int(max_examples),
    )

    selection_bias = {
        "left": _selection_bias_side(
            left,
            left_columns,
            left_matched_mask,
            target=target,
            bootstrap=selection_bias_bootstrap,
            max_columns=max_bias_columns,
            seed=seed,
        ),
        "right": _selection_bias_side(
            right,
            right_columns,
            right_matched_mask,
            target=target,
            bootstrap=selection_bias_bootstrap,
            max_columns=max_bias_columns,
            seed=seed,
        ),
    }

    return {
        "mode": "plaintext",
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
        "left_key": left_columns,
        "right_key": right_columns,
        "joined_rows": joined_rows,
        "cardinality": cardinality,
        "left": left_block,
        "right": right_block,
        "fan_out": fan_out,
        "shared_columns": shared_columns,
        "conflict_matrix": conflict_matrix,
        "selection_bias": selection_bias,
        "leakage": _leakage_block(
            left, right, left_columns, right_columns, target
        ),
        "scope": (
            "plaintext exact join on non-null keys; aggregate coverage, fan-out, "
            "shared-column conflicts, matched-vs-unmatched selection bias and leakage "
            "heuristics; bounded conflict examples only"
        ),
        "caveats": [
            "A high match rate does not validate a join semantically; inspect conflict "
            "rows and selection bias before materialising linked features.",
            "Selection-bias comparisons use numeric non-key features only and the "
            "marginal effect-size flags of api.cohort.compare_marginal.",
            "Leakage flags are heuristics (identifier-like names, near-unique strings, "
            "perfect target correlations/encodings); they identify candidates for "
            "review, not proof of leakage.",
        ],
        "provenance": {
            "generated_at": _now(),
            "numeric_tolerance": float(numeric_tolerance),
            "max_examples": int(max_examples),
            "selection_bias_bootstrap": int(selection_bias_bootstrap),
            "max_bias_columns": int(max_bias_columns),
            "seed": int(seed),
            "mode": "plaintext",
        },
    }
