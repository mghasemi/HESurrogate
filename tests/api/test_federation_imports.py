"""F1.3/F1.4: federation import routes, storage layout, caps and hostile archives."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import uuid
import zipfile

import numpy as np
import pytest
from starlette.testclient import TestClient

from api import acl, auth
from api.config import settings
from api.main import create_app
from hesurrogate.federation import ModelCard, save_model_card, schema_sha256


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


def _card(tmp_path, party: str = "party-a") -> ModelCard:
    return ModelCard(
        family="linear",
        feature_names=["f0", "f1"],
        dtypes=["float64", "float64"],
        hyperparams={"task": "classifier", "estimator": "LogisticRegression"},
        arrays={
            "coef": np.array([[0.5, -1.25]]),
            "intercept": np.array([0.1]),
            "classes": np.array([0, 1]),
        },
        party_id=party,
        created_at="2026-12-23T00:00:00+00:00",
        preprocessor_sha256="c" * 64,
    )


def _archive(tmp_path, party: str = "party-a") -> bytes:
    path = save_model_card(tmp_path / f"{party}.modelcard", _card(tmp_path, party))
    return path.read_bytes()


def _parts(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _pack(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def _replace(parts: dict[str, bytes], path: str, data: bytes) -> dict[str, bytes]:
    manifest = json.loads(parts["manifest.json"].decode("utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == path:
            entry["bytes"] = len(data)
            entry["sha256"] = hashlib.sha256(data).hexdigest()
    updated = dict(parts)
    updated[path] = data
    updated["manifest.json"] = json.dumps(manifest).encode("utf-8")
    return updated


def _upload(client, task: str, data: bytes, *, headers: dict | None = None, name: str = "card"):
    return client.post(
        f"/api/federation/{task}/imports",
        files={"file": (f"{name}.modelcard", data, "application/octet-stream")},
        headers=headers or {},
    )


def test_upload_list_detail_delete_lifecycle(tmp_path, client):
    task = f"fed-{uuid.uuid4().hex[:8]}"
    data = _archive(tmp_path)
    uploaded = _upload(client, task, data, name="party-a")
    assert uploaded.status_code == 201, uploaded.text
    record = uploaded.json()
    import_id = record["import_id"]
    assert record["family"] == "linear"
    assert record["party_id"] == "party-a"
    assert record["n_features"] == 2
    assert record["schema_sha256"] == schema_sha256(["f0", "f1"], ["float64", "float64"])
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["bytes"] == len(data)
    assert record["summary"]["arrays"]["coef"] == {"dtype": "float64", "shape": [1, 2]}

    stored = settings.task_federation_dir(task, kind="imports") / import_id
    assert {path.name for path in stored.iterdir()} == {
        "modelcard.json",
        "arrays.npz",
        "manifest.json",
        "upload.json",
    }
    upload_meta = json.loads((stored / "upload.json").read_text(encoding="utf-8"))
    assert upload_meta["uploader"] == "anonymous"
    assert upload_meta["filename"] == "party-a.modelcard"

    listed = client.get(f"/api/federation/{task}/imports")
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    assert listed.json()["limit"] == settings.max_imports_per_task
    assert listed.json()["imports"][0]["import_id"] == import_id

    detail = client.get(f"/api/federation/{task}/imports/{import_id}")
    assert detail.status_code == 200
    assert detail.json()["files"] and len(detail.json()["files"]) == 2

    deleted = client.delete(f"/api/federation/{task}/imports/{import_id}")
    assert deleted.status_code == 200
    assert not stored.exists()
    assert client.get(f"/api/federation/{task}/imports/{import_id}").status_code == 404
    assert client.delete(f"/api/federation/{task}/imports/{import_id}").status_code == 404


def test_import_cap_and_oversize_are_refused(tmp_path, client, monkeypatch):
    task = f"fed-{uuid.uuid4().hex[:8]}"
    data = _archive(tmp_path)
    monkeypatch.setattr(settings, "max_imports_per_task", 1, raising=False)
    assert _upload(client, task, data).status_code == 201
    second = _upload(client, task, data, name="second")
    assert second.status_code == 409
    assert "limit is 1" in second.json()["detail"]

    monkeypatch.setattr(settings, "max_modelcard_mb", 0, raising=False)
    other = f"fed-{uuid.uuid4().hex[:8]}"
    oversized = _upload(client, other, data)
    assert oversized.status_code == 413
    assert "upload limit" in oversized.json()["detail"]


def test_hostile_and_malformed_archives_are_refused_without_storing(tmp_path, client):
    task = f"fed-{uuid.uuid4().hex[:8]}"
    base = _archive(tmp_path)
    parts = _parts(base)

    document = json.loads(parts["modelcard.json"].decode("utf-8"))
    bad_doc = dict(parts)
    document["schema_version"] = "2"
    bad_doc = _replace(bad_doc, "modelcard.json", json.dumps(document).encode("utf-8"))

    with_pickle = dict(parts)
    with_pickle["model.pkl"] = b"pickled"
    with_slip = dict(parts)
    with_slip["../evil"] = b"x"

    object_buffer = io.BytesIO()
    np.savez(
        object_buffer,
        coef=np.array([{"a": 1}], dtype=object),
        intercept=np.array([0.1]),
        classes=np.array([0, 1]),
    )
    with_object = _replace(parts, "arrays.npz", object_buffer.getvalue())

    malformed_json = _replace(parts, "modelcard.json", b"{not json")

    cases = [
        (bad_doc, "schema_version must be '1'"),
        (with_pickle, "not allowed"),
        (with_slip, "path separator|relative path"),
        (with_object, "object arrays.*refused|plain numeric"),
        (malformed_json, r"modelcard\.json: not valid JSON"),
    ]
    for members, needle in cases:
        response = _upload(client, task, _pack(members))
        assert response.status_code == 422, response.text
        assert response.headers.get("X-Reason") == "invalid-modelcard"
        assert re.search(needle, response.json()["detail"]), response.json()["detail"]

    empty = _upload(client, task, b"")
    assert empty.status_code == 422
    assert empty.headers.get("X-Reason") == "empty-upload"

    listed = client.get(f"/api/federation/{task}/imports").json()
    assert listed["count"] == 0
    root = settings.task_federation_dir(task, kind="imports")
    assert not root.exists() or not any(entry.is_dir() for entry in root.iterdir())


def test_import_routes_respect_task_acl(tmp_path, client, monkeypatch):
    task = f"fed-{uuid.uuid4().hex[:8]}"
    data = _archive(tmp_path)
    monkeypatch.setattr(settings, "require_auth", True)
    owner = auth.store().create_user(f"owner-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    viewer = auth.store().create_user(f"viewer-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    stranger = auth.store().create_user(f"stranger-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    owner_key, _ = auth.store().create_api_key(owner["user_id"], "ci")
    viewer_key, _ = auth.store().create_api_key(viewer["user_id"], "ci")
    stranger_key, _ = auth.store().create_api_key(stranger["user_id"], "ci")

    uploaded = _upload(client, task, data, headers={"X-API-Key": owner_key})
    assert uploaded.status_code == 201, uploaded.text
    import_id = uploaded.json()["import_id"]
    assert uploaded.json()["uploader"] == owner["username"]
    acl.store().set_role(acl.TASK, task, viewer["user_id"], "viewer", granted_by=owner["user_id"])

    listed = client.get(f"/api/federation/{task}/imports", headers={"X-API-Key": viewer_key})
    assert listed.status_code == 200
    assert (
        client.get(
            f"/api/federation/{task}/imports/{import_id}", headers={"X-API-Key": viewer_key}
        ).status_code
        == 200
    )
    assert _upload(client, task, data, headers={"X-API-Key": viewer_key}).status_code == 403
    assert (
        client.delete(
            f"/api/federation/{task}/imports/{import_id}", headers={"X-API-Key": viewer_key}
        ).status_code
        == 403
    )
    # No grant for a stranger: 404, not 403 — the namespace must not leak (api.acl.require_role).
    assert (
        client.get(
            f"/api/federation/{task}/imports", headers={"X-API-Key": stranger_key}
        ).status_code
        == 404
    )
    assert (
        client.get(f"/api/federation/{task}/imports/{import_id}").status_code == 401
    )
    assert (
        client.delete(
            f"/api/federation/{task}/imports/{import_id}", headers={"X-API-Key": owner_key}
        ).status_code
        == 200
    )


def test_api_federation_module_imports_no_fhe_backend(tmp_path):
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["HESURROGATE_API_HOME"] = str(tmp_path / "api-home")
    code = (
        "import sys, api.federation; "
        "assert 'concrete' not in sys.modules, 'concrete imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'; print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
