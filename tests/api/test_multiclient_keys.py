"""Federation F0.1 / F5.1: two clients, two users, two evaluation keys, one circuit.

Fast tier pins the binding matrix without executing a circuit (fake key bytes): ownership
403, cross-version 409, key_uid+inline 409, unknown key 404, oversized key 413. The
``fhe_execute`` test does the real thing: two independent ``HEModelClient`` keygens uploaded
under two users, each encrypting its own rows, both decrypting correct predictions.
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

from api import auth
from api.config import settings
from api.keystore import EvaluationKeyStore
from api.main import create_app


@pytest.fixture(scope="module")
def compiled():
    """One compiled logistic-regression bundle and the API client that made it."""
    client = TestClient(create_app(mount_runtime=False))
    task = f"multikey-{uuid.uuid4().hex[:8]}"
    rng = np.random.default_rng(7)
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


def _client_user(prefix: str):
    username = f"{prefix}-{uuid.uuid4().hex[:6]}"
    user = auth.store().create_user(username, "correct-horse-1")
    secret, _ = auth.store().create_api_key(user["user_id"], "ci")
    return user, secret


def _payload_files():
    return [("payloads", ("row.bin", b"not-a-ciphertext", "application/octet-stream"))]


def test_two_users_hold_two_keys_on_one_circuit_and_bindings_hold(compiled, monkeypatch):
    client, task = compiled["client"], compiled["task"]
    monkeypatch.setattr(settings, "require_auth", True)
    alice, alice_secret = _client_user("alice")
    bob, bob_secret = _client_user("bob")

    uploads = []
    for user, secret in ((alice, alice_secret), (bob, bob_secret)):
        response = client.post(
            f"/api/keys/{task}/v1",
            content=f"evaluation-keys-of-{user['username']}".encode(),
            headers={"content-type": "application/octet-stream", "X-API-Key": secret},
        )
        assert response.status_code == 201, response.text
        uploads.append(response.json()["key_uid"])
    assert uploads[0] != uploads[1]

    alice_headers = {"X-API-Key": alice_secret}
    bob_headers = {"X-API-Key": bob_secret}

    # A third user cannot use either key (ownership is checked before any execution),
    # cannot describe them, and has no keys in their own listing.
    carol, carol_secret = _client_user("carol")
    carol_headers = {"X-API-Key": carol_secret}
    for uid in uploads:
        denied = client.post(
            f"/api/inference/{task}/v1/predict-fhe",
            files=_payload_files(),
            headers={"X-Key-UID": uid, **carol_headers},
        )
        assert denied.status_code == 403
        assert "another user" in denied.json()["detail"]
        assert client.get(f"/api/keys/{uid}", headers=carol_headers).status_code == 403
    assert client.get("/api/keys", headers=carol_headers).json()["keys"] == []
    assert carol["is_admin"] is False

    # Admin: lists only their own keys, but may describe any key_uid by id.
    admin = auth.store().create_user(
        f"admin-{uuid.uuid4().hex[:6]}", "correct-horse-1", is_admin=True
    )
    admin_secret, _ = auth.store().create_api_key(admin["user_id"], "ci")
    admin_headers = {"X-API-Key": admin_secret}
    assert client.get("/api/keys", headers=admin_headers).json()["keys"] == []
    for uid in uploads:
        described = client.get(f"/api/keys/{uid}", headers=admin_headers)
        assert described.status_code == 200
        assert described.json()["key_uid"] == uid

    # A key bound to another model version is a 409, not a wrong-answer execution.
    store = EvaluationKeyStore(settings.keys_dir)
    other_version = store.put(bob["user_id"], task, "v-next", b"keys-for-other-version")
    stale_bob = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=_payload_files(),
        headers={"X-Key-UID": other_version.key_uid, **bob_headers},
    )
    assert stale_bob.status_code == 409
    assert "bound to version" in stale_bob.json()["detail"]
    store.delete(other_version.key_uid)

    # A multipart upload may carry only the evaluation-key part; a secret-key part is 422.
    secret_part = client.post(
        f"/api/keys/{task}/v1",
        files=[
            ("evaluation_keys", ("ek.bin", b"public-keys", "application/octet-stream")),
            ("secret_key", ("sk.bin", b"PRIVATE-KEY", "application/octet-stream")),
        ],
        headers=alice_headers,
    )
    assert secret_part.status_code == 422
    assert secret_part.headers.get("X-Reason") == "unexpected-key-part"
    assert "unexpected multipart part" in secret_part.json()["detail"]
    only_secret = client.post(
        f"/api/keys/{task}/v1",
        files=[("secret_key", ("sk.bin", b"PRIVATE-KEY", "application/octet-stream"))],
        headers=alice_headers,
    )
    assert only_secret.status_code == 422
    assert only_secret.headers.get("X-Reason") == "unexpected-key-part"
    two_keys = client.post(
        f"/api/keys/{task}/v1",
        files=[
            ("evaluation_keys", ("ek.bin", b"public-keys", "application/octet-stream")),
            ("file", ("ek2.bin", b"public-keys", "application/octet-stream")),
        ],
        headers=alice_headers,
    )
    assert two_keys.status_code == 422
    assert two_keys.headers.get("X-Reason") == "missing-key-part"

    # Another user's key_uid is forbidden, not merely unbound.
    foreign = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=_payload_files(),
        headers={"X-Key-UID": uploads[0], "X-API-Key": bob_secret},
    )
    assert foreign.status_code == 403
    assert "another user" in foreign.json()["detail"]

    # Each user's listing shows only their own key, and a foreign key description is 403.
    # (The ownership gate is *also* exercised on `/predict-fhe` above; the own-key path
    # through real evaluation is asserted by the ``fhe_execute`` test below, because sending
    # a malformed payload into the runtime would import concrete in a worker thread and
    # poison main-thread compilation in the same pytest process.)
    listed = client.get("/api/keys", headers=alice_headers).json()["keys"]
    assert [entry["key_uid"] for entry in listed] == [uploads[0]]
    bob_listed = client.get("/api/keys", headers=bob_headers).json()["keys"]
    assert [entry["key_uid"] for entry in bob_listed] == [uploads[1]]
    own_description = client.get(f"/api/keys/{uploads[0]}", headers=alice_headers)
    assert own_description.status_code == 200
    foreign_description = client.get(f"/api/keys/{uploads[1]}", headers=alice_headers)
    assert foreign_description.status_code == 403

    both = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[
            ("payloads", ("row.bin", b"ciphertext", "application/octet-stream")),
            ("evaluation_keys", ("keys.bin", b"keys", "application/octet-stream")),
        ],
        headers={"X-Key-UID": uploads[0], **alice_headers},
    )
    assert both.status_code == 409

    unknown = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=_payload_files(),
        headers={"X-Key-UID": "no-such-key", **alice_headers},
    )
    assert unknown.status_code == 404

    store = EvaluationKeyStore(settings.keys_dir)
    older = store.put(alice["user_id"], task, "some-older-version", b"keys")
    stale = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=_payload_files(),
        headers={"X-Key-UID": older.key_uid, **alice_headers},
    )
    assert stale.status_code == 409
    assert "bound to version" in stale.json()["detail"]
    store.delete(older.key_uid)

    monkeypatch.setattr(settings, "max_evaluation_key_mb", 0, raising=False)
    oversized = client.post(
        f"/api/keys/{task}/v1",
        content=b"x" * 1024,
        headers={"content-type": "application/octet-stream", **alice_headers},
    )
    assert oversized.status_code == 413


@pytest.mark.fhe_execute
def test_two_clients_two_users_each_infer_under_own_key(compiled, tmp_path, monkeypatch):
    from hesurrogate.bundle.registry import HEModelRegistry
    from hesurrogate.runtime.client import HEModelClient

    client, task, X = compiled["client"], compiled["task"], compiled["X"]
    # Fetch the shared client specs before turning authentication on (no credential yet).
    specs = client.get(f"/api/models/{task}/v1/client-specs").content
    specs_dir = tmp_path / "specs"
    with zipfile.ZipFile(io.BytesIO(specs)) as archive:
        archive.extractall(specs_dir)

    clients = [
        HEModelClient(specs_dir, key_dir=tmp_path / f"keys-{name}") for name in ("a", "b")
    ]
    for model_client in clients:
        model_client.generate_keys()

    monkeypatch.setattr(settings, "require_auth", True)
    users = [_client_user("alice"), _client_user("bob")]
    credentials = []
    for (user, secret), model_client in zip(users, clients, strict=True):
        uploaded = client.post(
            f"/api/keys/{task}/v1",
            content=model_client.evaluation_keys(),
            headers={"content-type": "application/octet-stream", "X-API-Key": secret},
        )
        assert uploaded.status_code == 201, uploaded.text
        credentials.append((user, secret, uploaded.json()["key_uid"]))

    def sender(secret: str, key_uid: str):
        def send(request):
            response = client.post(
                f"/api/inference/{task}/v1/predict-fhe",
                files=[
                    ("payloads", (f"row-{index}.bin", payload, "application/octet-stream"))
                    for index, payload in enumerate(request.payloads)
                ],
                headers={"X-Key-UID": key_uid, "X-API-Key": secret},
            )
            assert response.status_code == 200, response.text
            return response.content

        return send

    registry = HEModelRegistry(settings.registry_dir)
    bundle = registry.load_version(task, "v1", verify=True)
    bundle.recompile(X)
    simulated = bundle.pipeline.predict_proba_with(X[:2], fhe="simulate")
    simulated_labels = np.asarray(bundle.pipeline.predict_simulate(X[:2])).ravel()

    for model_client, (_user, secret, key_uid) in zip(clients, credentials, strict=True):
        request = model_client.prepare_request(X[:2])
        values = model_client.decrypt(sender(secret, key_uid)(request), n_rows=2)
        np.testing.assert_allclose(values, simulated, atol=1e-6)
        labels = np.argmax(values, axis=1)
        assert np.array_equal(labels, simulated_labels)

    # Bob cannot use Alice's key_uid even though both keys live on the same task/version.
    alice_uid = credentials[0][2]
    bob_secret = credentials[1][1]
    forbidden = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=_payload_files(),
        headers={"X-Key-UID": alice_uid, "X-API-Key": bob_secret},
    )
    assert forbidden.status_code == 403
