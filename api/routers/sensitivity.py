"""Dataset-level feature analysis (plaintext): sensitivity and correlation pruning.

These routes wrap ``SKSurrogate.SensAprx`` and ``SKSurrogate.CorrelationThreshold`` over
the numeric feature columns of a stored partition. They are **plaintext, client-side**
diagnostics: no circuit is compiled or queried, and the sensitivity surrogate is a
regressor fitted on the observed partition, not the FHE model.

Non-numeric feature columns are excluded and reported; the target must be numeric for
sensitivity (use ``POST /api/datasets/{task}/encode-target`` to cast a label column).
Sensitivity runs as a background job because SALib sampling multiplies the feature count;
correlation pruning and the correlation matrix are synchronous.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from .. import partitions as store
from ..deps import not_found, task_access, unprocessable
from ..jobs import job_manager

router = APIRouter(
    prefix="/api/sensitivity",
    tags=["feature-analysis"],
    dependencies=[Depends(task_access)],
)

SENSITIVITY_METHODS = ("sobol", "morris", "delta-mmnt")

#: Numeric features a single analysis accepts; SALib sampling grows with this count.
MAX_FEATURES = 50


class SensitivityRequest(BaseModel):
    """Sobol / Morris / delta sensitivity over numeric partition features."""

    partition: str = "train"
    method: str = "sobol"
    n_features_to_select: int = Field(default=10, ge=1, le=100)
    num_smpl: int = Field(default=512, ge=8, le=4096)
    max_rows: int = Field(default=5000, ge=50, le=50000)


def _load_partition(task_name: str, partition: str):
    try:
        return store.load_partition(task_name, partition)
    except store.PartitionError as error:
        raise not_found(str(error)) from error


def _numeric_projection(task_name: str, partition: str, *, require_numeric_target: bool):
    """Numeric feature matrix and target for a partition, with excluded columns named."""
    frame = _load_partition(task_name, partition)
    config = store.read_task_config(task_name)
    target = config.get("target")
    if not target:
        raise unprocessable(
            "This task has no target column. Set one with PUT "
            f"/api/datasets/{task_name}/target first.",
            reason="no-target",
        )
    if target not in frame.columns:
        raise unprocessable(
            f"target {target!r} is not a column of partition {partition!r}",
            reason="unknown-target",
        )
    ignored = set(config.get("ignored_columns") or [])
    features: list[str] = []
    excluded: list[str] = []
    for column in frame.columns:
        if column == target or column in ignored:
            continue
        series = frame[column]
        if _is_numeric(series):
            features.append(str(column))
        else:
            excluded.append(str(column))
    if not features:
        raise unprocessable(
            "No numeric feature columns to analyse — encode or drop non-numeric columns first.",
            reason="no-numeric-features",
        )
    if len(features) > MAX_FEATURES:
        excluded.extend(features[MAX_FEATURES:])
        features = features[:MAX_FEATURES]

    target_series = frame[target]
    y = None
    if require_numeric_target:
        if not _is_numeric(target_series):
            raise unprocessable(
                f"target {target!r} is not numeric. Encode it first with "
                f"POST /api/datasets/{task_name}/encode-target.",
                reason="non-numeric-target",
            )
        y = target_series.astype(float)
    return frame, features, excluded, str(target), y


def _is_numeric(series) -> bool:
    import pandas as pd

    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


@router.post("/{task_name}/run")
def run_sensitivity(task_name: str, body: SensitivityRequest) -> dict[str, Any]:
    """Submit a sensitivity-analysis job and return its job id immediately."""
    if body.method not in SENSITIVITY_METHODS:
        raise unprocessable(
            f"method must be one of {list(SENSITIVITY_METHODS)}", reason="unknown-method"
        )
    frame, features, excluded, target, y = _numeric_projection(
        task_name, body.partition, require_numeric_target=True
    )
    # Bound the rows before sampling inside the job; keep the request JSON-serialisable.
    X = frame[features].astype(float).to_numpy()
    y_values = y.to_numpy()
    if body.max_rows and len(X) > body.max_rows:
        import numpy as np

        rng = np.random.default_rng(0)
        positions = np.sort(rng.choice(len(X), size=body.max_rows, replace=False))
        X = X[positions]
        y_values = y_values[positions]
    if len(X) < 8:
        raise unprocessable(
            f"partition {body.partition!r} has fewer than 8 usable rows", reason="too-few-rows"
        )

    def factory(_job_id: str):
        def run() -> dict[str, Any]:
            from SKSurrogate import SensAprx

            analyzer = SensAprx(
                n_features_to_select=body.n_features_to_select,
                method=body.method,
                num_smpl=body.num_smpl,
            )
            analyzer.fit(X, y_values)
            weights = [_finite(value) for value in analyzer.weights_]
            top_indices = [
                int(index) for index in analyzer.top_features_[: body.n_features_to_select]
            ]
            return {
                "method": body.method,
                "estimator": getattr(analyzer, "delta_estimator_", None),
                "partition": body.partition,
                "target": target,
                "feature_columns": features,
                "excluded_feature_names": excluded,
                "row_count": int(len(X)),
                "num_smpl": body.num_smpl,
                "n_features_to_select": body.n_features_to_select,
                "top_feature_indices": top_indices,
                "top_feature_names": [features[index] for index in top_indices],
                "weights": weights,
                "interpretation": {
                    "category": "input_sensitivity",
                    "measure": body.method,
                    "causal_effect": False,
                    "limitations": [
                        (
                            "Sensitivity describes the fitted surrogate's response over "
                            "method-generated independent input ranges based on observed "
                            "feature bounds plus a margin."
                        ),
                        (
                            "Only numeric feature columns participate: non-numeric columns are "
                            "excluded (see excluded_feature_names) because the sampling "
                            "procedure and its surrogate regressor are numeric."
                        ),
                        (
                            "This is a plaintext dataset analysis, not a query on the FHE "
                            "model; correlated features and identifiers may produce unrealistic "
                            "perturbations and these indices are not causal effects."
                        ),
                    ],
                },
            }

        return run

    def metadata(_job_id: str) -> dict[str, Any]:
        return {
            "request": body.model_dump(mode="json"),
            "estimator": "SensAprx",
        }

    job_id = job_manager.submit(
        task_name,
        "sensitivity",
        factory,
        metadata_factory=metadata,
        label=f"{body.method} sensitivity ({body.partition})",
    )
    return {"job_id": job_id, "status": "queued", "kind": "sensitivity"}


@router.post("/{task_name}/correlation-threshold")
def run_correlation_threshold(
    task_name: str,
    threshold: float = Query(0.7, ge=0.0, le=1.0),
    partition: str = "train",
) -> dict[str, Any]:
    """Fast synchronous Pearson-correlation feature pruning."""
    from SKSurrogate import CorrelationThreshold

    frame, features, excluded, _target, _y = _numeric_projection(
        task_name, partition, require_numeric_target=False
    )
    X = frame[features].astype(float).to_numpy()
    selector = CorrelationThreshold(threshold=threshold)
    selector.fit(X)
    kept = list(selector.indices)
    dropped = sorted(set(range(len(features))) - set(kept))
    return {
        "threshold": threshold,
        "partition": partition,
        "feature_columns": features,
        "kept_feature_names": [features[index] for index in kept],
        "dropped_feature_names": [features[index] for index in dropped],
        "excluded_feature_names": excluded,
        "row_count": int(len(X)),
        "interpretation": {
            "category": "numeric_only",
            "note": (
                "Pearson correlation is undefined for non-numeric columns; they are excluded "
                "from pruning and reported separately."
            ),
        },
    }


@router.get("/{task_name}/correlation-matrix")
def get_correlation_matrix(
    task_name: str,
    partition: str = "train",
    max_features: int = Query(60, ge=2, le=200),
) -> dict[str, Any]:
    """Pearson correlation matrix of the numeric feature columns."""
    import pandas as pd

    frame, features, excluded, _target, _y = _numeric_projection(
        task_name, partition, require_numeric_target=False
    )
    if len(features) > max_features:
        excluded.extend(features[max_features:])
        features = features[:max_features]
    matrix = pd.DataFrame(frame[features].astype(float)).corr()
    values = [
        [_finite(matrix.iloc[row, column]) for column in range(len(features))]
        for row in range(len(features))
    ]
    return {
        "task_name": task_name,
        "partition": partition,
        "kind": "correlation",
        "labels": features,
        "columns": features,
        "values": values,
        "excluded_feature_names": excluded,
        "row_count": int(len(frame)),
        "interpretation": {
            "category": "descriptive_association",
            "measure": "Pearson correlation",
            "causal_effect": False,
        },
    }


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None
