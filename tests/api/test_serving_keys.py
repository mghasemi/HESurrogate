"""Evaluation keys and zero-trust encrypted inference (plan §6.1–§6.4).

Two tiers live in this module:

* **fast / simulated** — client-specs content, key binding, ownership, version mismatch,
  transport refusals, oversized keys, and the standalone ``serve_fhe`` app.
* **frontier-tier** — ``test_round_trip_is_bit_exact_for_this_circuit`` keygens and executes
  for real. It is marked ``fhe_execute`` because equality between simulation and execution
  is *not* a universal property on this stack: it holds for the linear circuits used here,
  and the gate compares decisions rather than asserting it in general.
"""

from __future__ import annotations

import io
import time
import uuid
import zipfile

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.keystore import EvaluationKeyStore, KeyError_
from api.main import create_app


@pytest.fixture(scope="module")
def compiled():
    """One compiled bundle, a client-side pipeline, and the API client that made them."""
    client = TestClient(create_app(mount_runtime=False))
    task = f"serve-{uuid.uuid4().hex[:8]}"
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(2.5, 1, (30, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * 30 + [1.0] * 30
    for name in ("train", "calibration", "test"):
        response = client.post(
            f"/api/datasets/{task}/partitions",
            files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201, response.text
    submitted = client.post(
        f"/api/bundles/{task}/v1/compile",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
        },
    )
    job_id = submitted.json()["job_id"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            break
        time.sleep(0.25)
    assert record["status"] == "completed", record.get("error")
    return {"client": client, "task": task, "version": "v1", "X": X}


def test_client_specs_is_the_client_only_package(compiled):
    client, task = compiled["client"], compiled["task"]
    response = client.get(f"/api/models/{task}/v1/client-specs")
    assert response.status_code == 200, response.text
    assert response.headers["X-Model-Version"] == "v1"
    names = set(zipfile.ZipFile(io.BytesIO(response.content)).namelist())
    assert "client.zip" in names
    # The circuit must never travel to a client.
    assert not any(name.endswith("server.zip") for name in names)


def test_a_key_is_bound_to_one_user_task_and_version(compiled, tmp_path):
    task = compiled["task"]
    store = EvaluationKeyStore(tmp_path)
    record = store.put(7, task, "v1", b"public-evaluation-keys")
    assert record.user_id == 7 and record.model_version == "v1"
    fetched, payload = store.get(record.key_uid)
    assert payload == b"public-evaluation-keys"
    assert fetched.sha256 == record.sha256
    # The metadata listing never carries key bytes.
    listing = store.list(7)
    assert listing and "payload" not in listing[0]


def test_the_store_refuses_empty_oversized_and_over_cap_keys(compiled, tmp_path, monkeypatch):
    task = compiled["task"]
    store = EvaluationKeyStore(tmp_path)
    with pytest.raises(KeyError_):
        store.put(1, task, "v1", b"")
    monkeypatch.setattr("api.keystore.settings.max_evaluation_key_mb", 0, raising=False)
    with pytest.raises(KeyError_):
        store.put(1, task, "v1", b"x" * 1024)
    monkeypatch.undo()
    monkeypatch.setattr("api.keystore.settings.max_keys_per_task", 1, raising=False)
    store.put(1, task, "v2", b"one")
    with pytest.raises(KeyError_):
        store.put(1, task, "v2", b"two")


def test_key_upload_requires_the_version_to_exist(compiled):
    client, task = compiled["client"], compiled["task"]
    response = client.post(
        f"/api/keys/{task}/does-not-exist",
        content=b"keys",
        headers={"content-type": "application/octet-stream"},
    )
    assert response.status_code == 404


def test_predict_fhe_refuses_plaintext_json(compiled):
    client, task = compiled["client"], compiled["task"]
    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe", json={"features": [[1, 2, 3, 4]]}
    )
    assert response.status_code == 415
    assert "client" in response.json()["detail"].lower()


def test_predict_fhe_needs_ciphertexts_and_a_key(compiled):
    client, task = compiled["client"], compiled["task"]
    # A multipart body without payloads is a client error, not a crash.
    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files={"evaluation_keys": ("keys.bin", b"keys", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "payloads" in response.json()["detail"]


def test_serve_fhe_serves_one_bundle_without_the_control_plane(compiled):
    """The standalone app needs no registry, database or auth service."""
    from api.config import settings
    from hesurrogate.bundle.registry import HEModelRegistry
    from hesurrogate.serve_fhe import create_app as create_serving_app

    registry = HEModelRegistry(settings.registry_dir)
    bundle = registry.bundle_path(compiled["task"], "v1")
    app = create_serving_app(bundle)
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["keys"]["keys"] == 0
    ready = client.get("/ready").json()
    assert ready["target"]["arch"]
    specs = client.get("/client-specs")
    assert specs.status_code == 200
    assert specs.headers["content-type"] == "application/zip"
    # Same zero-trust rule as the full API.
    assert client.post("/predict-fhe", json={"features": [[1, 2, 3, 4]]}).status_code == 415
    uploaded = client.post(
        "/keys", content=b"evaluation-keys", headers={"content-type": "application/octet-stream"}
    )
    assert uploaded.status_code == 201
    assert uploaded.json()["key_uid"]


@pytest.mark.fhe_execute
def test_round_trip_is_bit_exact_for_this_circuit(compiled):
    """Upload keys, post ciphertexts, decrypt locally, and agree with ``simulate``.

    This is the only claim in the API that is not simulation. It is asserted for a **linear**
    4-bit circuit, where simulation and encrypted execution have reproduced exactly on every
    run of this stack; the general rule (compare decisions over two keygens) lives in the
    release gate.
    """
    import tempfile
    from pathlib import Path

    from hesurrogate.runtime.client import HEModelClient

    client, task = compiled["client"], compiled["task"]
    specs = client.get(f"/api/models/{task}/v1/client-specs").content
    directory = Path(tempfile.mkdtemp(prefix="specs-"))
    with zipfile.ZipFile(io.BytesIO(specs)) as archive:
        archive.extractall(directory)

    model_client = HEModelClient(directory)
    model_client.generate_keys()
    uploaded = client.post(
        f"/api/keys/{task}/v1",
        content=model_client.evaluation_keys(),
        headers={"content-type": "application/octet-stream"},
    )
    assert uploaded.status_code == 201, uploaded.text
    key_uid = uploaded.json()["key_uid"]

    X = compiled["X"][:3]

    def send(request):
        response = client.post(
            f"/api/inference/{task}/v1/predict-fhe",
            files=[
                ("payloads", (f"row-{index}.bin", payload, "application/octet-stream"))
                for index, payload in enumerate(request.payloads)
            ],
            headers={"X-Key-UID": key_uid},
        )
        assert response.status_code == 200, response.text
        assert response.headers["X-Model-Version"] == "v1"
        assert "X-FHE-Execution-Ms" in response.headers
        return response.content

    encrypted_labels = np.asarray(model_client.predict(X, send)).ravel()

    from api.config import settings
    from hesurrogate.bundle.registry import HEModelRegistry

    registry = HEModelRegistry(settings.registry_dir)
    bundle = registry.load_version(task, "v1", verify=True)
    bundle.recompile(X)  # attach a circuit for the simulated reference
    simulated = np.asarray(bundle.pipeline.predict_simulate(X)).ravel()
    assert np.array_equal(encrypted_labels, simulated)


def test_key_upload_records_the_circuit_ciphertext_format(compiled):
    client, task = compiled["client"], compiled["task"]
    response = client.post(
        f"/api/keys/{task}/v1",
        content=b"public-evaluation-keys",
        headers={"content-type": "application/octet-stream"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["ciphertext_format"] == "concrete"
    listed = client.get("/api/keys").json()["keys"]
    match = next(entry for entry in listed if entry["key_uid"] == body["key_uid"])
    assert match["ciphertext_format"] == "concrete"
    revoked = client.delete(f"/api/keys/{body['key_uid']}")
    assert revoked.status_code == 200


def test_a_lifecycle_alias_resolves_for_client_specs_and_keys(compiled):
    """``production`` is a lifecycle alias, not a version id: serving refs must resolve it."""
    client, task = compiled["client"], compiled["task"]
    promoted = client.post(
        f"/api/registry/{task}/v1/promote", json={"state": "production"}
    )
    assert promoted.status_code == 200, promoted.text
    specs = client.get(f"/api/models/{task}/production/client-specs")
    assert specs.status_code == 200, specs.text
    assert specs.headers["X-Model-Version"] == "v1"
    uploaded = client.post(
        f"/api/keys/{task}/production",
        content=b"public-evaluation-keys",
        headers={"content-type": "application/octet-stream"},
    )
    assert uploaded.status_code == 201, uploaded.text
    assert uploaded.json()["model_version"] == "v1"
    revoked = client.delete(f"/api/keys/{uploaded.json()['key_uid']}")
    assert revoked.status_code == 200
