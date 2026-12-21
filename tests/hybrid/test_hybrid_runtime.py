"""Hybrid runtime routes: concrete's contract, limits, and key lifecycle (no encryption)."""

from __future__ import annotations

import time

import pytest
from starlette.testclient import TestClient

from hesurrogate.runtime.server.hybrid import (
    KeyPolicy,
    LimitExceededError,
    UnknownKeyError,
    UnknownResourceError,
    create_hybrid_app,
)


def _client(bundle, tmp_path, **policy_kwargs):
    app = create_hybrid_app(
        bundle["path"], key_root=tmp_path / "keys", policy=KeyPolicy(**policy_kwargs)
    )
    return TestClient(app), app.state.hybrid_runtime


def test_health_lists_models_and_policy(hybrid_bundle, tmp_path):
    client, _ = _client(hybrid_bundle, tmp_path)
    payload = client.get("/health").json()
    assert payload["structure"] == "hybrid"
    assert payload["models"] == ["mlp"]
    assert payload["keys"] == {"keys": 0, "bytes": 0}
    assert payload["policy"]["max_key_bytes"] > 0


def test_module_and_shape_listing(hybrid_bundle, tmp_path):
    client, _ = _client(hybrid_bundle, tmp_path)
    assert client.get("/list_modules", params={"model_name": "mlp"}).json() == ["linear1"]
    shapes = client.get(
        "/list_shapes", params={"model_name": "mlp", "module_name": "linear1"}
    ).json()
    assert len(shapes) == 1 and "1" in shapes[0]


def test_client_spec_is_a_zip(hybrid_bundle, tmp_path):
    client, _ = _client(hybrid_bundle, tmp_path)
    shape = client.get(
        "/list_shapes", params={"model_name": "mlp", "module_name": "linear1"}
    ).json()[0]
    response = client.get(
        "/get_client",
        params={"model_name": "mlp", "module_name": "linear1", "input_shape": shape},
    )
    assert response.status_code == 200
    assert response.content[:2] == b"PK"


def test_key_upload_and_limits(hybrid_bundle, tmp_path):
    client, runtime = _client(
        hybrid_bundle, tmp_path, max_key_bytes=32, max_keys=2, max_total_bytes=48
    )
    shape = client.get(
        "/list_shapes", params={"model_name": "mlp", "module_name": "linear1"}
    ).json()[0]
    fields = {"model_name": "mlp", "module_name": "linear1", "input_shape": shape}

    ok = client.post("/add_key", data=fields, files={"key": ("k", b"x" * 16)})
    assert ok.status_code == 200 and len(ok.json()["uid"]) == 36
    assert runtime.key_usage() == {"keys": 1, "bytes": 16}

    too_big = client.post("/add_key", data=fields, files={"key": ("k", b"x" * 64)})
    assert too_big.status_code == 413

    assert client.post("/add_key", data=fields, files={"key": ("k", b"y" * 16)}).status_code == 200
    assert client.post("/add_key", data=fields, files={"key": ("k", b"z" * 16)}).status_code == 413

    assert client.post("/add_key", data=fields, files={"key": ("k", b"")}).status_code == 422


def test_unknown_module_and_shape_are_refused(hybrid_bundle, tmp_path):
    client, runtime = _client(hybrid_bundle, tmp_path)
    assert (
        client.get("/list_shapes", params={"model_name": "mlp", "module_name": "nope"}).status_code
        == 404
    )
    assert client.get("/list_modules", params={"model_name": "nope"}).status_code == 404
    with pytest.raises(UnknownResourceError):
        runtime.list_modules("nope")


def test_compute_refuses_unknown_key_and_accepts_a_known_one(hybrid_bundle, tmp_path):
    client, runtime = _client(hybrid_bundle, tmp_path)
    shape = client.get(
        "/list_shapes", params={"model_name": "mlp", "module_name": "linear1"}
    ).json()[0]
    fields = {"model_name": "mlp", "module_name": "linear1", "input_shape": shape}
    missing = client.post(
        "/compute", data={**fields, "uid": "does-not-exist"}, files={"model_input": ("i", b"x")}
    )
    assert missing.status_code == 410

    uid = client.post("/add_key", data=fields, files={"key": ("k", b"k" * 8)}).json()["uid"]
    # A bogus ciphertext reaches concrete's deserializer and fails there (not silently).
    with pytest.raises((RuntimeError, ValueError)):
        runtime.compute(b"not-a-ciphertext", uid, **fields)
    with pytest.raises(UnknownKeyError):
        runtime.compute(b"x", "missing", **fields)


def test_expired_keys_are_swept(hybrid_bundle, tmp_path):
    client, runtime = _client(hybrid_bundle, tmp_path, ttl_seconds=0.0)
    shape = client.get(
        "/list_shapes", params={"model_name": "mlp", "module_name": "linear1"}
    ).json()[0]
    fields = {"model_name": "mlp", "module_name": "linear1", "input_shape": shape}
    uid = client.post("/add_key", data=fields, files={"key": ("k", b"k" * 8)}).json()["uid"]
    time.sleep(0.01)
    assert runtime.sweep() == 1
    response = client.post(
        "/compute", data={**fields, "uid": uid}, files={"model_input": ("i", b"x")}
    )
    assert response.status_code == 410


def test_limit_errors_are_typed():
    assert issubclass(LimitExceededError, Exception)
