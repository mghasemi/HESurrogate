"""API skeleton: app factory, health/readiness, error envelope, request id.

Every assertion here is about a contract a client depends on: the envelope keys, the
``X-Request-ID`` echo, and readiness reporting the versions a run would actually use.
Nothing in this module compiles a circuit or executes keys, so it belongs to the fast tier.
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from api.main import create_app


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


def test_health_is_cheap_and_echoes_a_request_id(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]
    # Every response carries a request id, and a caller-supplied one is honoured
    # verbatim so a trace can span the client and the API.
    assert response.headers["X-Request-ID"]
    echoed = client.get("/api/health", headers={"X-Request-ID": "trace-123"})
    assert echoed.headers["X-Request-ID"] == "trace-123"


def test_ready_reports_the_versions_and_target_a_run_would_use(client):
    body = client.get("/api/ready").json()
    assert body["status"] in {"ready", "degraded"}
    assert set(body["checks"]) == {"storage_writable", "compiler_linker", "registry_root"}
    environment = body["environment"]
    # The pins this project is built around: a readiness probe that cannot name the FHE
    # stack is not telling a deployment anything useful.
    assert environment["packages"]["concrete-ml"]
    assert environment["packages"]["concrete-python"]
    assert environment["target"]["arch"]
    assert environment["target"]["os"]
    assert environment["target"]["device"] == "cpu"


def test_policy_publishes_the_omitted_workflows_as_data(client):
    policy = client.get("/api/policy").json()
    names = {entry["workflow"] for entry in policy["excluded_server_workflows"]}
    assert {"monitoring", "retraining", "serve_forecast"} <= names


def test_unknown_route_uses_the_error_envelope(client):
    response = client.get("/api/there-is-no-such-route")
    assert response.status_code == 404
    body = response.json()
    assert set(body) >= {"detail", "status", "error", "request_id"}
    assert body["status"] == 404
    assert body["error"] == "not_found"
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_validation_errors_are_422_with_field_names(client):
    response = client.post("/api/auth/login", json={"username": "someone"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "unprocessable_entity"
    assert isinstance(body["detail"], list) and body["detail"]
    assert any("password" in item for item in body["detail"])


def test_missing_dashboard_is_a_404_not_a_traceback(tmp_path):
    app = create_app(mount_runtime=False, webui_dir=tmp_path / "absent.html")
    response = TestClient(app).get("/")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_app_factory_is_repeatable():
    """Two apps in one process must not share storage objects."""
    first = create_app(mount_runtime=False)
    second = create_app(mount_runtime=False)
    assert first.state.store is not second.state.store
