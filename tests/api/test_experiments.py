"""FHE experiments: catalogue, submission, leaderboard and the refusals that precede a job.

A run compiles small circuits inside its isolated child process, which the fast tier allows
(millisecond compiles). What is asserted is the *contract*: a request the stack cannot honour
is refused synchronously with a reason, a submission returns a job id, and the finished row
carries a mode, a bit-width and the clear-vs-simulated delta — never a bare accuracy.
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


def _task() -> str:
    return f"exp-{uuid.uuid4().hex[:8]}"


def _frame(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (n, 4)), rng.normal(2.5, 1, (n, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * n + [1.0] * n
    return frame


def _register(client, task: str, names=("train", "calibration")) -> pd.DataFrame:
    frame = _frame()
    for name in names:
        response = client.post(
            f"/api/datasets/{task}/partitions",
            files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201, response.text
    return frame


def _wait(client, job_id: str, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    record: dict = {}
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            return record
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish: {record.get('status')!r}")


def test_catalog_is_the_compilable_allow_list(client):
    body = client.get("/api/experiments/catalog").json()
    names = {entry["name"] for entry in body["estimators"]}
    assert "LogisticRegression" in names
    # KNeighborsClassifier is the catalogue's documented exclusion (no FHE compile path).
    assert "KNeighborsClassifier" not in names
    assert body["evaluation_modes"] == ["simulate", "clear"]
    assert "simulate" in body["note"]


def test_an_unknown_estimator_is_refused_before_a_job_exists(client):
    task = _task()
    _register(client, task)
    response = client.post(
        f"/api/experiments/{task}/run", json={"estimator": "KNeighborsClassifier"}
    )
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "fhe-request-refused"


def test_rounding_bits_on_a_sklearn_terminal_is_refused(client):
    task = _task()
    _register(client, task)
    response = client.post(
        f"/api/experiments/{task}/run",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"rounding_threshold_bits": [4, 6]},
        },
    )
    assert response.status_code == 422
    assert "rounding_threshold_bits" in str(response.json()["detail"])


def test_a_task_without_a_target_is_refused(client):
    task = _task()
    frame = _frame()
    client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": ("train.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data={"name": "train"},
    )
    response = client.post(f"/api/experiments/{task}/run", json={})
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "dataset-unusable"


def test_a_search_returns_labelled_numbers(client):
    task = _task()
    _register(client, task)
    response = client.post(
        f"/api/experiments/{task}/run",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
            "search": {"cv": 2, "max_iter": 2, "min_evals": 2},
        },
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]

    # Nothing is fitted yet: asking for the leaderboard now is a conflict, not an empty row.
    assert client.get(f"/api/experiments/{task}/{job_id}/leaderboard").status_code == 409

    record = _wait(client, job_id)
    assert record["status"] == "completed", record.get("error")
    board = client.get(f"/api/experiments/{task}/{job_id}/leaderboard").json()["leaderboard"]
    assert board["mode"] == "simulate"
    assert board["n_bits"] == 4
    assert 0.0 <= board["accuracy_simulated"] <= 1.0
    assert 0.0 <= board["accuracy_clear"] <= 1.0
    assert board["clear_vs_simulated_delta"] is not None
    assert board["max_integer_bit_width"] >= 1
    assert board["programmable_bootstrap_count"] is not None

    dataset = client.get(f"/api/experiments/{task}/{job_id}/leaderboard").json()["dataset"]
    # The row names the exact bytes it was fitted on.
    assert len(dataset["partition_sha256"]) == 64
    assert dataset["target_dtype"] == "int64"


def test_an_unknown_job_is_404_and_a_finished_one_cannot_resume(client):
    task = _task()
    assert client.get(f"/api/experiments/{task}/nope/leaderboard").status_code == 404
    assert client.post(f"/api/experiments/{task}/nope/resume").status_code == 404

    _register(client, task)
    response = client.post(
        f"/api/experiments/{task}/run",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
            "search": {"cv": 2, "max_iter": 1, "min_evals": 1},
        },
    )
    job_id = response.json()["job_id"]
    record = _wait(client, job_id)
    assert record["status"] == "completed"
    # A finished job is not resumable: the answer is a conflict with the reason.
    resume = client.post(f"/api/experiments/{task}/{job_id}/resume")
    assert resume.status_code == 409


def test_the_baseline_is_one_candidate_not_a_search(client):
    task = _task()
    _register(client, task)
    response = client.post(
        f"/api/experiments/{task}/baseline", json={"estimator": "LogisticRegression"}
    )
    assert response.status_code == 202
    record = _wait(client, response.json()["job_id"])
    assert record["status"] == "completed", record.get("error")
    spec = record["result"]["spec"]
    assert spec["n_bits"] == [4, 4]
    assert spec["max_iter"] == 1
    assert record["kind"] == "fhe_baseline"
