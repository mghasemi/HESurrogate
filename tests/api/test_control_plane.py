"""Control plane: experiment endpoint, leaderboard store, registry views, dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from api.main import create_control_plane

LEGACY_DASHBOARD = Path(__file__).resolve().parents[2] / "webui" / "legacy" / "index.html"


@pytest.fixture()
def control_plane(tmp_path, registry):
    app = create_control_plane(
        state_dir=tmp_path / "state",
        registry_root=registry["root"],
        mount_runtime=True,
        # Pin the legacy dashboard so the test does not depend on whether a Vite build
        # (webui/dist, git-ignored) happens to exist in the working tree.
        webui_dir=LEGACY_DASHBOARD,
    )
    return TestClient(app), tmp_path / "state"


def _payload(X, y, n_bits: int = 4) -> dict:
    return {
        "estimator": "LogisticRegression",
        "n_bits_min": n_bits,
        "n_bits_max": n_bits,
        "max_bit_width": 24,
        "max_iter": 2,
        "min_evals": 2,
        "cv": 2,
        "simulate": True,
        "random_state": 0,
        "dataset": {"features": X.tolist(), "target": y.tolist()},
    }


def test_health_and_dashboard(control_plane):
    client, _ = control_plane
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["runtime_mounted"] is True
    page = client.get("/")
    assert page.status_code == 200
    assert "HESurrogate control plane" in page.text
    assert "Run demo experiment" in page.text


def test_experiment_is_run_and_stored(control_plane, registry):
    client, state = control_plane
    response = client.post("/api/experiments", json=_payload(registry["X"], registry["y"]))
    assert response.status_code == 200, response.text
    row = response.json()
    board = row["leaderboard"]
    assert board["estimator"] == "LogisticRegression"
    assert board["mode"] == "simulate"
    assert 0.0 <= board["accuracy_simulated"] <= 1.0
    assert board["max_integer_bit_width"] and board["max_integer_bit_width"] > 0
    assert "audit" in row
    stored = json.loads(
        (state / "experiments.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert stored["experiment_id"] == row["experiment_id"]

    listed = client.get("/api/experiments").json()["experiments"]
    assert listed[0]["experiment_id"] == row["experiment_id"]


def test_experiment_validation_is_a_400(control_plane, registry):
    client, _ = control_plane
    bad = _payload(registry["X"], registry["y"])
    bad["estimator"] = "KNeighborsClassifier"
    assert client.post("/api/experiments", json=bad).status_code == 400
    too_wide = _payload(registry["X"], registry["y"])
    too_wide["n_bits_min"] = 9
    assert client.post("/api/experiments", json=too_wide).status_code == 400
    no_rows = _payload(registry["X"], registry["y"])
    no_rows["dataset"]["features"] = no_rows["dataset"]["features"][:3]
    no_rows["dataset"]["target"] = no_rows["dataset"]["target"][:3]
    assert client.post("/api/experiments", json=no_rows).status_code == 400


def test_registry_views_and_verify(control_plane, registry):
    client, _ = control_plane
    models = client.get("/api/registry").json()["models"]
    assert models[0]["task_name"] == registry["task_name"]
    detail = client.get(
        f"/api/registry/{registry['task_name']}/{registry['version']}"
    ).json()
    assert detail["artifacts"]["client.zip"]["sha256"]
    verdict = client.get(
        f"/api/registry/{registry['task_name']}/{registry['version']}/verify"
    ).json()
    assert verdict["verified"] is True
    assert client.get("/api/registry/missing/1").status_code == 404


def test_policy_and_runtime_mount(control_plane):
    client, _ = control_plane
    policy = client.get("/api/policy").json()
    names = {entry["workflow"] for entry in policy["excluded_server_workflows"]}
    assert {"monitoring", "retraining", "serve_forecast"} <= names
    assert client.get("/runtime/api/health").status_code == 200
    # The mounted runtime must not accept plaintext either.
    response = client.post(
        "/runtime/api/models/toy-classifier/latest/predict-fhe",
        json={"features": [[1, 2, 3, 4]]},
    )
    assert response.status_code == 415


def test_experiments_append_newest_first(control_plane, registry):
    client, _ = control_plane
    first = client.post("/api/experiments", json=_payload(registry["X"], registry["y"])).json()
    second = client.post("/api/experiments", json=_payload(registry["X"], registry["y"])).json()
    listed = client.get("/api/experiments").json()["experiments"]
    assert [row["experiment_id"] for row in listed] == [
        second["experiment_id"],
        first["experiment_id"],
    ]
    json.dumps(listed)  # every stored row survives a JSON roundtrip
