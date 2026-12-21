"""Small matrix helpers shared by the Phase 5 diagnostics.

The diagnostics must work on whatever the client side was fitted on: a NumPy array
or a pandas frame whose column order the boundary check enforces. Rebuilding a frame
as an array would trip sklearn's feature-name validation, so every helper copies the
container it was given and edits a single column through it.

Nothing here imports the FHE backend, ``SALib`` or ``matplotlib``.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

__all__ = [
    "as_array",
    "column_values",
    "copy_matrix",
    "feature_names",
    "jsonable",
    "n_rows",
    "permute_column",
    "resolve_feature",
    "set_column",
    "subsample_rows",
    "take_rows",
]


def feature_names(X: Any, n_features: int) -> list[str]:
    """Column names when ``X`` is a frame, else ``x0…x{n-1}``."""
    if hasattr(X, "columns"):
        return [str(name) for name in X.columns]
    if len(X) and np.ndim(X[0]) == 0:
        n_features = 1
    return [f"x{i}" for i in range(n_features)]


def n_rows(X: Any) -> int:
    """Number of rows without materialising the matrix."""
    return int(len(X))


def copy_matrix(X: Any):
    """A writable copy that keeps a frame a frame."""
    return X.copy() if hasattr(X, "iloc") else np.array(X, dtype=float, copy=True)


def column_values(X: Any, index: int) -> np.ndarray:
    """Positional column as a NumPy array (frames go through ``iloc``)."""
    if hasattr(X, "iloc"):
        return np.asarray(X.iloc[:, index])
    return np.asarray(X[:, index])


def set_column(X: Any, index: int, values: Any):
    """Copy ``X`` and replace one positional column."""
    out = copy_matrix(X)
    if hasattr(out, "iloc"):
        out.iloc[:, index] = values
    else:
        out[:, index] = values
    return out


def permute_column(X: Any, index: int, rng: np.random.Generator):
    """Copy ``X`` with one column shuffled — the permutation-importance primitive."""
    values = column_values(X, index)
    return set_column(X, index, values[rng.permutation(values.size)])


def take_rows(X: Any, index: Any):
    """Row subset that keeps a frame a frame (positional ``iloc``)."""
    if hasattr(X, "iloc"):
        return X.iloc[np.asarray(index)]
    return np.asarray(X, dtype=float)[np.asarray(index)]


def resolve_feature(feature: str | int, names: list[str]) -> int:
    """Map a feature name or positional index onto a validated column index."""
    if isinstance(feature, str):
        if feature not in names:
            raise ValueError(f"Unknown feature {feature!r}; available: {names}")
        return names.index(feature)
    if isinstance(feature, (int, np.integer)) and not isinstance(feature, bool):
        index = int(feature)
        if not -len(names) <= index < len(names):
            raise ValueError(f"Feature index {index} is out of range for {len(names)} features.")
        return index % len(names)
    raise ValueError(f"Features are selected by name or integer index; got {feature!r}.")


def subsample_rows(X: Any, max_samples: int | None, rng: np.random.Generator):
    """Deterministic row subsample; returns ``(X_subset, positional_indices)``."""
    n = n_rows(X)
    if max_samples is None or n <= max_samples:
        return X, np.arange(n)
    indices = np.sort(rng.choice(n, size=int(max_samples), replace=False))
    return take_rows(X, indices), indices


def as_array(X: Any) -> np.ndarray:
    """Plain float array, for arithmetic that does not go back to the model."""
    return np.asarray(X, dtype=float)


def jsonable(value: Any) -> Any:
    """Convert NumPy/dataclass payloads into ``json.dumps``-safe structures.

    Telemetry is reported, stored and diffed; a NumPy scalar that survives into a
    report would make ``json.dumps`` raise at the consumer instead of here.
    """
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
