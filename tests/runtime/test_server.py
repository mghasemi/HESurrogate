"""Server runtime: target gating, thread policy, client specs, and HTTP endpoints."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from hesurrogate.runtime.client import HEModelClient
from hesurrogate.runtime.server import (
    HEModelServer,
    ModelNotFound,
    RuntimePool,
    TargetMismatchError,
    apply_thread_environment,
    check_target,
    excluded_workflows,
)
from hesurrogate.runtime.server.app import create_app
from hesurrogate.runtime.server.policy import assert_route_allowed


# ------------------------------------------------------------------ target gate
def test_target_must_match_this_host(registry, bundle_dir):
    manifest = json.loads(
        next(bundle_dir.glob("*.manifest.json")).read_text(encoding="utf-8")
    )
    recorded = manifest["configuration"]["fhe"]["target"]
    host = check_target(recorded)
    assert host["arch"] == recorded["arch"]

    tampered = dict(recorded, arch="arm64" if recorded["arch"] != "arm64" else "x86_64")
    with pytest.raises(TargetMismatchError, match="different host"):
        check_target(tampered)
    with pytest.raises(TargetMismatchError, match="records no target"):
        check_target(None)


def test_thread_environment_is_pinned_once(monkeypatch):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    first = apply_thread_environment(1)
    assert first["applied"] and not first["existing"]
    second = apply_thread_environment(1)
    assert not second["applied"]
    assert second["existing"]["OMP_NUM_THREADS"] == "1"
    forced = apply_thread_environment(2, force=True)
    assert forced["applied"]["OMP_NUM_THREADS"] == "2"
    with pytest.raises(ValueError, match="positive integer"):
        apply_thread_environment(0)


# -------------------------------------------------------------------- registry
def test_pool_lists_and_resolves_bundles(registry):
    pool = RuntimePool(registry["root"])
    entries = pool.entries()
    assert [(entry["task_name"], entry["model_version"]) for entry in entries] == [
        (registry["task_name"], registry["version"])
    ]
    server = pool.server(registry["task_name"], registry["version"])
    metadata = server.metadata()
    assert metadata["task_name"] == registry["task_name"]
    assert metadata["model_version"] == registry["version"]
    assert set(metadata["artifacts"]) == {
        "preprocessor.joblib",
        "quantized_model.joblib",
        "client.zip",
        "server.zip",
    }
    with pytest.raises(ModelNotFound, match="available"):
        pool.server(registry["task_name"], "does-not-exist")


def test_client_specs_archive_carries_verified_artifacts(registry, bundle_dir):
    server = HEModelServer(bundle_dir)
    archive = server.client_specs_archive()
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        names = set(bundle.namelist())
        assert {
            "client.zip",
            "preprocessor.joblib",
            "README.txt",
        } <= names
        assert any(name.endswith("manifest.json") for name in names)
        client_zip = bundle.read("client.zip")
    recorded = {
        entry["path"]: entry["sha256"]
        for entry in json.loads(
            next(bundle_dir.glob("*.manifest.json")).read_text(encoding="utf-8")
        )["artifacts"]
    }
    assert hashlib.sha256(client_zip).hexdigest() == recorded["client.zip"]


# ----------------------------------------------------------------------- policy
def test_excluded_workflows_are_named_and_routes_are_checked():
    names = {entry["workflow"] for entry in excluded_workflows()}
    assert names == {"monitoring", "explain_row", "retraining", "ensembling", "serve_forecast"}
    with pytest.raises(ValueError, match="excluded server-side workflow"):
        assert_route_allowed("/api/monitoring")
    assert_route_allowed("/api/models/task/version/predict-fhe")


# ------------------------------------------------------------------------- HTTP
@pytest.fixture()
def http(registry):
    from starlette.testclient import TestClient

    app = create_app(registry["root"], threads=1)
    return TestClient(app), app


def test_health_and_models_endpoints(http, registry):
    client, app = http
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["threads"]["threads"] == 1

    models = client.get("/api/models").json()["models"]
    assert models[0]["task_name"] == registry["task_name"]
    assert models[0]["target"]["arch"]

    paths = {route.path for route in app.routes}
    assert "/api/models/{task_name}/{model_version}/predict-fhe" in paths
    assert not any("/monitoring" in path or "/retraining" in path for path in paths)


def test_policy_endpoint_lists_the_exclusions(http):
    client, _ = http
    payload = client.get("/api/policy").json()
    assert payload["runtime"] == "fhe-server"
    names = {entry["workflow"] for entry in payload["excluded_server_workflows"]}
    assert "monitoring" in names


def test_client_specs_endpoint_serves_the_archive(http, registry):
    client, _ = http
    response = client.get(
        f"/api/models/{registry['task_name']}/{registry['version']}/client-specs"
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
        assert "client.zip" in bundle.namelist()


def test_unknown_model_is_404(http):
    client, _ = http
    response = client.get("/api/models/nope/1/client-specs")
    assert response.status_code == 404
    response = client.post(
        "/api/models/nope/1/predict-fhe",
        files=[("evaluation_keys", ("k", b"x", "application/octet-stream")),
               ("payloads", ("p", b"x", "application/octet-stream"))],
    )
    assert response.status_code == 404


def test_plaintext_bodies_are_refused(http, registry):
    client, _ = http
    response = client.post(
        f"/api/models/{registry['task_name']}/{registry['version']}/predict-fhe",
        json={"features": [[1.0, 2.0, 3.0, 4.0]]},
    )
    assert response.status_code == 415
    assert "Plaintext features are refused" in response.json()["detail"]


def test_missing_payloads_is_400(http, registry):
    client, _ = http
    response = client.post(
        f"/api/models/{registry['task_name']}/{registry['version']}/predict-fhe",
        files=[("evaluation_keys", ("k", b"x", "application/octet-stream"))],
    )
    assert response.status_code == 400


def test_architecture_mismatch_maps_to_409(http, registry, monkeypatch):
    client, app = http

    def refuse(*_args, **_kwargs):
        raise TargetMismatchError("compiled for arm64")

    monkeypatch.setattr(app.state.pool, "server", refuse)
    response = client.get(
        f"/api/models/{registry['task_name']}/{registry['version']}/client-specs"
    )
    assert response.status_code == 409


@pytest.mark.fhe_execute
def test_encrypted_roundtrip_over_http(http, registry, tmp_path):
    client, _ = http
    download = client.get(
        f"/api/models/{registry['task_name']}/{registry['version']}/client-specs"
    )
    assert download.status_code == 200
    specs_dir = tmp_path / "client-specs"
    specs_dir.mkdir()
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        archive.extractall(specs_dir)

    # The downloaded archive is a client-only distribution: no server.zip, no model.
    sdk = HEModelClient(specs_dir, key_dir=tmp_path / "keys")
    assert sdk.verification["missing_allowed"]
    sdk.generate_keys()
    X = registry["X"][:3]
    request = sdk.prepare_request(X)
    files = [
        ("evaluation_keys", ("ek.bin", request.evaluation_keys, "application/octet-stream"))
    ] + [
        ("payloads", (f"p{index}.bin", payload, "application/octet-stream"))
        for index, payload in enumerate(request.payloads)
    ]
    response = client.post(
        f"/api/models/{registry['task_name']}/{registry['version']}/predict-fhe",
        files=files,
    )
    assert response.status_code == 200, response.text
    assert response.headers["x-hesurrogate-rows"] == "3"
    values = sdk.decrypt(response.content, n_rows=3)
    np.testing.assert_allclose(
        values, registry["pipeline"].predict_proba_with(X, fhe="simulate"), atol=1e-6
    )
