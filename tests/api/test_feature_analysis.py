"""Dataset-level feature analysis routes (/api/sensitivity): sensitivity, pruning, matrix.

These are plaintext analyses over a stored partition; the sensitivity job wraps
``SKSurrogate.SensAprx`` and is polled through the normal job endpoints.
"""

from __future__ import annotations

import time
import uuid

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


@pytest.fixture()
def task() -> str:
    return f"feat-{uuid.uuid4().hex[:8]}"


def _upload(client, task: str, frame: pd.DataFrame, *, target: str = "y"):
    return client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": ("rows.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data={"name": "train", "target": target},
    )


def _numeric_frame(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=n)
    x2 = x1 * 0.98 + rng.normal(scale=0.05, size=n)
    x3 = rng.normal(size=n)
    y = 2.0 * x1 - 0.5 * x3 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "city": list("abc") * (n // 3), "y": y})


def test_correlation_pruning_drops_the_collinear_feature(client, task):
    assert _upload(client, task, _numeric_frame()).status_code == 201
    response = client.post(
        f"/api/sensitivity/{task}/correlation-threshold",
        params={"threshold": 0.9, "partition": "train"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["feature_columns"]) == {"x1", "x2", "x3"}
    assert body["excluded_feature_names"] == ["city"]
    assert len(body["dropped_feature_names"]) == 1
    assert len(body["kept_feature_names"]) == 2


def test_correlation_matrix_is_square_and_excludes_text(client, task):
    assert _upload(client, task, _numeric_frame()).status_code == 201
    response = client.get(
        f"/api/sensitivity/{task}/correlation-matrix",
        params={"partition": "train"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["labels"] == body["columns"] == ["x1", "x2", "x3"]
    assert len(body["values"]) == 3
    assert all(len(row) == 3 for row in body["values"])
    assert body["excluded_feature_names"] == ["city"]


def test_sensitivity_requires_a_numeric_target(client, task):
    frame = _numeric_frame()
    frame["y"] = list("ab") * 30
    assert _upload(client, task, frame).status_code == 201
    response = client.post(
        f"/api/sensitivity/{task}/run",
        json={"partition": "train", "method": "sobol", "num_smpl": 8},
    )
    assert response.status_code == 422
    assert response.headers.get("X-Reason") == "non-numeric-target"


def test_sensitivity_job_completes_with_weights(client, task):
    assert _upload(client, task, _numeric_frame()).status_code == 201
    submitted = client.post(
        f"/api/sensitivity/{task}/run",
        json={
            "partition": "train",
            "method": "sobol",
            "num_smpl": 8,
            "n_features_to_select": 2,
        },
    )
    assert submitted.status_code == 200, submitted.text
    job_id = submitted.json()["job_id"]

    deadline = time.time() + 90
    record = None
    while time.time() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record["status"] in {"completed", "failed", "cancelled", "timed_out"}:
            break
        time.sleep(0.2)
    assert record is not None
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert result["method"] == "sobol"
    assert result["feature_columns"] == ["x1", "x2", "x3"]
    assert result["excluded_feature_names"] == ["city"]
    assert len(result["weights"]) == 3
    assert all(value is None or np.isfinite(value) for value in result["weights"])
    assert len(result["top_feature_names"]) == 2
    assert set(result["top_feature_names"]).issubset({"x1", "x2", "x3"})
