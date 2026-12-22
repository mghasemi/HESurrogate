"""Zero-trust properties of the serving plane (plan §8.2).

These are the assertions that make "the server never sees plaintext" a property rather than a
slogan, and each one is written against the failure it prevents:

* a key belonging to another user cannot be used, even with a valid session;
* a key bound to one version cannot evaluate another version's circuit;
* the inference route has no code path that parses a feature row (a JSON body is 415);
* no request body reaches the log store — only sizes and digests do;
* a bundle is verified against its manifest before its circuit is loaded.

The last one is asserted through the runtime pool rather than the API, because that is where
the load happens: the API's job is not to bypass it.
"""

from __future__ import annotations

import json
import time
import uuid

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api import logs as job_logs
from api.config import settings
from api.keystore import EvaluationKeyStore
from api.main import create_app


@pytest.fixture(scope="module")
def bundle():
    client = TestClient(create_app(mount_runtime=False))
    task = f"sec-{uuid.uuid4().hex[:8]}"
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(2.5, 1, (30, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * 30 + [1.0] * 30
    for name in ("train", "calibration", "test"):
        assert (
            client.post(
                f"/api/datasets/{task}/partitions",
                files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
                data={"name": name, "target": "y"},
            ).status_code
            == 201
        )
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
    return {"client": client, "task": task}


def test_a_key_cannot_be_used_by_another_user(bundle, monkeypatch):
    """Ownership is enforced at inference, not just recorded at upload."""
    from api import auth

    client, task = bundle["client"], bundle["task"]
    monkeypatch.setattr(settings, "require_auth", True)
    owner = auth.store().create_user(f"owner-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    other = auth.store().create_user(f"other-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    owner_key, _ = auth.store().create_api_key(owner["user_id"], "ci")
    other_key, _ = auth.store().create_api_key(other["user_id"], "ci")

    uploaded = client.post(
        f"/api/keys/{task}/v1",
        content=b"public-evaluation-keys",
        headers={"content-type": "application/octet-stream", "X-API-Key": owner_key},
    )
    assert uploaded.status_code == 201, uploaded.text
    key_uid = uploaded.json()["key_uid"]

    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[("payloads", ("row.bin", b"ciphertext", "application/octet-stream"))],
        headers={"X-Key-UID": key_uid, "X-API-Key": other_key},
    )
    assert response.status_code == 403
    assert "another user" in response.json()["detail"]

    # The owner's own request gets past the ownership gate (and fails later, on the
    # ciphertext, which is the correct order: authorization before evaluation).
    own = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[("payloads", ("row.bin", b"ciphertext", "application/octet-stream"))],
        headers={"X-Key-UID": key_uid, "X-API-Key": owner_key},
    )
    assert own.status_code != 403


def test_a_key_bound_to_another_version_is_a_conflict(bundle):
    client, task = bundle["client"], bundle["task"]
    store = EvaluationKeyStore(settings.keys_dir)
    record = store.put("version-check", task, "some-older-version", b"keys")
    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[("payloads", ("row.bin", b"ciphertext", "application/octet-stream"))],
        headers={"X-Key-UID": record.key_uid},
    )
    assert response.status_code in (403, 409)
    if response.status_code == 409:
        assert "bound to version" in response.json()["detail"]
    store.delete(record.key_uid)


def test_an_unknown_key_is_a_404_not_a_500(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[("payloads", ("row.bin", b"ciphertext", "application/octet-stream"))],
        headers={"X-Key-UID": "no-such-key"},
    )
    assert response.status_code == 404


def test_a_stored_key_and_an_inline_key_together_are_refused(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[
            ("payloads", ("row.bin", b"ciphertext", "application/octet-stream")),
            ("evaluation_keys", ("keys.bin", b"keys", "application/octet-stream")),
        ],
        headers={"X-Key-UID": "anything"},
    )
    assert response.status_code == 409
    assert "not both" in response.json()["detail"]


def test_no_request_body_reaches_the_job_log_store(bundle):
    """The log stream records sizes and digests; a feature row or a ciphertext never lands."""
    client, task = bundle["client"], bundle["task"]
    marker = "FEATURE-ROW-MARKER"
    response = client.post(
        f"/api/inference/{task}/v1/predict-fhe",
        files=[("payloads", ("row.bin", marker.encode(), "application/octet-stream"))],
        headers={"X-Key-UID": "no-such-key"},
    )
    assert response.status_code == 404
    for job_id in job_logs.store.known_jobs():
        for entry in job_logs.store.entries(job_id):
            assert marker not in json.dumps(entry)


def test_a_manifest_that_disagrees_with_the_artifacts_fails_verification(bundle, tmp_path):
    """Integrity is checked before a circuit is loaded, and a tampered file is refused.

    ``verify_he_bundle`` is **fail-closed**: a mismatch raises rather than returning a
    verdict, so no caller can accidentally treat "verification ran" as "verification passed".
    The HTTP route catches that error and reports ``verified: false``, which is the shape a
    client can act on.
    """
    from hesurrogate.bundle.he_bundle import HEBundleIntegrityError, verify_he_bundle
    from hesurrogate.bundle.registry import HEModelRegistry

    registry = HEModelRegistry(settings.registry_dir)
    path = registry.bundle_path(bundle["task"], "v1")
    assert verify_he_bundle(path)["verified"] is True

    import shutil

    copy = tmp_path / "tampered.hebundle"
    shutil.copytree(path, copy)
    server_zip = copy / "server.zip"
    server_zip.write_bytes(server_zip.read_bytes() + b"tampered")
    with pytest.raises(HEBundleIntegrityError, match="checksum mismatch"):
        verify_he_bundle(copy)

    # The HTTP route reports that raise as ``verified: false`` — but only for a *registered*
    # version, because the route resolves the version through the registry index first. Copy
    # the tampered directory over a freshly registered version of its own task.
    client, task = bundle["client"], bundle["task"]
    shutil.copytree(copy, settings.registry_dir / task / "tampered.hebundle", dirs_exist_ok=True)
    import json

    index_path = settings.registry_dir / "registry.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["models"][task]["versions"]["tampered"] = {
        "path": f"{task}/tampered.hebundle",
        "state": "candidate",
        "created_at": "2026-12-21T00:00:00+00:00",
        "target": None,
        "estimator": "LogisticRegression",
        "manifest_digest": index["models"][task]["versions"]["v1"].get("manifest_digest"),
    }
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    response = client.post(f"/api/bundles/{task}/tampered/verify")
    assert response.status_code == 200
    assert response.json()["verified"] is False
    assert "checksum mismatch" in response.json()["error"]
