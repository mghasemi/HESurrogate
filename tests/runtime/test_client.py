"""Client SDK: schema refusals, key handling, and a real encrypted roundtrip."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hesurrogate.runtime.client import (
    ClientError,
    FeatureSchemaError,
    HEModelClient,
    InputRangeError,
)
from hesurrogate.runtime.protocol import RemoteResponse
from hesurrogate.runtime.server import HEModelServer


@pytest.fixture()
def client(bundle_dir, tmp_path):
    return HEModelClient(bundle_dir, key_dir=tmp_path / "keys")


@pytest.fixture()
def server(bundle_dir):
    return HEModelServer(bundle_dir)


def _send(server):
    def send(request):
        return RemoteResponse(tuple(server.run(request.evaluation_keys, request.payloads)))

    return send


# ------------------------------------------------------------------ metadata
def test_client_reads_the_bundle_schema(client, registry):
    health = client.health()
    assert health["task"] == "classifier"
    assert health["classes"] == [0, 1]
    assert health["n_features"] == 4
    assert health["feature_names"] is None  # fitted on an array, not a frame
    assert health["mode"] == "client"
    assert health["task_name"] == registry["task_name"]
    assert health["model_version"] == registry["version"]
    assert len(health["client_specs_sha256"]) == 64


def test_key_dir_inside_the_bundle_is_refused(bundle_dir):
    with pytest.raises(ClientError, match="outside the bundle"):
        HEModelClient(bundle_dir, key_dir=bundle_dir / "keys")


# ------------------------------------------------------------------- schema
def test_schema_validation_refuses_bad_batches(client, registry):
    X = registry["X"]
    with pytest.raises(FeatureSchemaError, match="2-D"):
        client.transform(X[0])
    with pytest.raises(FeatureSchemaError, match="expects 4"):
        client.transform(X[:, :3])
    broken = X.copy()
    broken[0, 0] = np.nan
    with pytest.raises(FeatureSchemaError, match="NaN/inf"):
        client.transform(broken)
    with pytest.raises(FeatureSchemaError, match="at least one row"):
        client.transform(X[:0])


def test_frame_columns_must_match_the_fitted_order(client):
    frame = pd.DataFrame(
        np.zeros((3, 4)), columns=["age", "income", "debt", "score"]
    )
    client.feature_names = ["age", "income", "debt", "score"]
    client.transform(frame)
    with pytest.raises(FeatureSchemaError, match="Column mismatch"):
        client.transform(frame[["income", "age", "debt", "score"]])


def test_max_rows_bounds_the_batch(bundle_dir, registry, tmp_path):
    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys", max_rows=2)
    with pytest.raises(FeatureSchemaError, match="max_rows=2"):
        client.transform(registry["X"][:3])


def test_prepare_request_needs_keys(client, registry):
    with pytest.raises(ClientError, match="generate_keys"):
        client.prepare_request(registry["X"][:2])


# --------------------------------------------------------------- encrypted
@pytest.mark.fhe_execute
def test_encrypted_roundtrip_matches_simulation(client, registry, server):
    X = registry["X"]
    client.generate_keys()
    request = client.prepare_request(X[:3])
    assert request.n_rows == 3
    assert len(request.payloads) == 3
    assert request.fingerprint

    outputs = RemoteResponse(tuple(server.run(request.evaluation_keys, request.payloads)))
    values = client.decrypt(outputs, n_rows=3)

    expected = registry["pipeline"].predict_proba_with(X[:3], fhe="simulate")
    np.testing.assert_allclose(values, expected, atol=1e-6)
    labels = client.predict(X[:3], _send(server))
    np.testing.assert_array_equal(labels, registry["pipeline"].predict_simulate(X[:3]))


@pytest.mark.fhe_execute
def test_encrypted_roundtrip_with_input_guard_and_drift_hook(
    bundle_dir, registry, server, tmp_path
):
    seen: list[dict] = []
    client = HEModelClient(
        bundle_dir,
        key_dir=tmp_path / "guard-keys",
        input_guard="reject",
        on_drift=seen.append,
    )
    X = registry["X"]
    client.generate_keys()
    request = client.prepare_request(X[:3])
    assert request.n_rows == 3
    outputs = RemoteResponse(tuple(server.run(request.evaluation_keys, request.payloads)))
    values = client.decrypt(outputs, n_rows=3)
    expected = registry["pipeline"].predict_proba_with(X[:3], fhe="simulate")
    np.testing.assert_allclose(values, expected, atol=1e-6)
    assert seen and seen[-1]["event"] == "drift"
    assert client.last_input_report["ok"] is True
    assert client.last_drift_report["profile_available"] is True
    bad = X[:1].copy()
    bad[0, 0] = client.calibration_profile["client"]["max"][0] + 5.0
    with pytest.raises(InputRangeError):
        client.prepare_request(bad)


@pytest.mark.fhe_execute
def test_audit_hooks_see_plaintext_but_never_break_inference(client, registry, server):
    X = registry["X"]
    client.generate_keys()
    seen = []

    def on_request(context):
        seen.append(("request", context["n_rows"], context["task"]))

    def on_response(context):
        seen.append(("response", context["n_rows"], context["n_outputs"]))

    client.on_request = on_request
    client.on_response = on_response
    client.predict(X[:2], _send(server))
    assert seen == [("request", 2, "classifier"), ("response", 2, 2)]

    def broken(context):
        raise RuntimeError("audit backend down")

    client.on_request = broken
    client.predict(X[:1], _send(server))
    assert client.hook_failures and "audit backend down" in client.hook_failures[0]["error"]


# ------------------------------------------------------- batch + .hepayloads
class _StubCPUClient:
    """Stand-in for concrete's FHEModelClient so batch/container logic stays Tier 1."""

    def __init__(self):
        self.encrypted: list[bytes] = []
        self.decrypted = 0

    def generate_private_and_evaluation_keys(self, force=False):  # pragma: no cover
        return None

    def get_serialized_evaluation_keys(self):
        return b"STUB-EK"

    def quantize_encrypt_serialize(self, batch):
        value = float(np.asarray(batch)[0, 0])
        payload = f"CT:{value:.6f}".encode()
        self.encrypted.append(payload)
        return payload

    def deserialize_decrypt_dequantize(self, payload):
        self.decrypted += 1
        value = float(bytes(payload).decode().split(":")[1])
        return np.array([1.0, 0.0]) if value < 0 else np.array([0.0, 1.0])


def _stub_client(bundle_dir, tmp_path, monkeypatch, *, max_rows: int = 512, key_set="ks-1"):
    import hesurrogate.runtime.client.client as client_module

    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys", max_rows=max_rows)
    (tmp_path / "keys" / key_set).mkdir(parents=True, exist_ok=True)
    stub = _StubCPUClient()
    monkeypatch.setattr(client, "_cpu_client", lambda: stub)
    # keep the module reference live for clarity
    assert client_module is not None
    return client, stub


def test_encrypt_rows_chunks_by_max_rows_and_matches_prepare_request(
    bundle_dir, registry, tmp_path, monkeypatch
):
    client, stub = _stub_client(bundle_dir, tmp_path, monkeypatch, max_rows=2)
    X = registry["X"][:5]
    events = []
    client.on_request = events.append
    payloads = client.encrypt_rows(X)
    assert len(payloads) == 5
    assert [event["row_index"] for event in events] == [
        [0, 1],
        [2, 3],
        [4],
    ]
    # Each chunk matches the single-chunk prepare_request payloads.
    assert payloads[:2] == list(client.prepare_request(X[:2]).payloads)
    assert payloads[2:4] == list(client.prepare_request(X[2:4]).payloads)
    assert payloads[4:] == list(client.prepare_request(X[4:5]).payloads)

    with pytest.raises(FeatureSchemaError, match="at least one row"):
        client.encrypt_rows(X[:0])
    no_keys = HEModelClient(bundle_dir, key_dir=tmp_path / "empty-keys")
    with pytest.raises(ClientError, match="generate_keys"):
        no_keys.encrypt_rows(X[:1])


def test_predict_batch_streams_chunks_and_returns_labels_or_probabilities(
    bundle_dir, registry, tmp_path, monkeypatch
):
    client, stub = _stub_client(bundle_dir, tmp_path, monkeypatch, max_rows=2)
    X = registry["X"][:5]
    requests_per_call: list[int] = []

    def send(request):
        requests_per_call.append(request.n_rows)
        return RemoteResponse(tuple(request.payloads))

    labels = client.predict_batch(X, send, chunk_size=2)
    assert requests_per_call == [2, 2, 1]
    assert labels.shape == (5,)
    assert set(labels) <= {0, 1}
    assert stub.decrypted == 5

    # Default stride is max_rows; DataFrame input goes through .iloc chunking.
    requests_per_call.clear()
    frame = pd.DataFrame(X)
    default_labels = client.predict_batch(frame, send)
    assert requests_per_call == [2, 2, 1]
    np.testing.assert_array_equal(default_labels, labels)

    requests_per_call.clear()
    probabilities = client.predict_batch(X, send, chunk_size=1, proba=True)
    assert requests_per_call == [1, 1, 1, 1, 1]
    assert probabilities.shape == (5, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(
        np.argmax(probabilities, axis=1),
        labels,
    )

    with pytest.raises(ClientError, match="chunk_size"):
        client.predict_batch(X, send, chunk_size=0)
    with pytest.raises(ClientError, match="exceeds max_rows"):
        client.predict_batch(X, send, chunk_size=3)
    with pytest.raises(FeatureSchemaError, match="at least one row"):
        client.predict_batch(X[:0], send)
    client.task = "regressor"
    with pytest.raises(ClientError, match="classifier"):
        client.predict_batch(X, send, proba=True)


def test_hepayloads_roundtrip_is_ciphertext_only_and_records_metadata(
    bundle_dir, registry, tmp_path, monkeypatch
):
    import json
    import zipfile

    from hesurrogate.runtime.client import (
        HEPAYLOADS_SCHEMA_VERSION,
        read_hepayloads,
    )

    client, stub = _stub_client(bundle_dir, tmp_path, monkeypatch, max_rows=2)
    X = registry["X"][:5]
    out = tmp_path / "rows.hepayloads"
    meta = client.write_hepayloads(X, out, created_at="2026-12-23T00:00:00+00:00")
    assert out.is_file()
    assert meta["path"] == str(out)
    assert meta["row_count"] == 5
    assert meta["schema_version"] == HEPAYLOADS_SCHEMA_VERSION
    assert meta["schema_sha256"] == client.schema_sha256
    assert meta["key_set_id"] == client.key_set_id
    assert meta["created_at"] == "2026-12-23T00:00:00+00:00"
    assert meta["task_name"] == client.task_name
    assert meta["model_version"] == client.model_version

    loaded_meta, payloads = read_hepayloads(out)
    assert loaded_meta == {key: meta[key] for key in loaded_meta}
    assert len(payloads) == 5
    assert payloads == stub.encrypted
    assert client.load_hepayloads(out) == payloads

    with zipfile.ZipFile(out) as archive:
        names = sorted(archive.namelist())
        assert names == ["request.json"] + [f"row-{i:06d}.bin" for i in range(5)]
        request_text = archive.read("request.json").decode()
        assert set(json.loads(request_text)) == {
            "schema_version",
            "schema_sha256",
            "key_set_id",
            "row_count",
            "created_at",
            "task_name",
            "model_version",
        }
        assert "feature_names" not in request_text
        for member in names:
            assert member == "request.json" or member.endswith(".bin")
            assert not member.endswith((".csv", ".npy", ".pkl", ".joblib"))

    # The archive is bound to this client: wrong schema, version, task or key set refuses.
    import shutil

    copy_path = tmp_path / "bound.hepayloads"
    shutil.copyfile(out, copy_path)
    original_schema = client.schema_sha256
    client.schema_sha256 = "0" * 64
    with pytest.raises(Exception, match="schema hash"):
        client.load_hepayloads(copy_path)
    client.schema_sha256 = original_schema
    original_version = client.model_version
    client.model_version = "other-version"
    with pytest.raises(Exception, match="model version"):
        client.load_hepayloads(copy_path)
    client.model_version = original_version
    original_task = client.task_name
    client.task_name = "other-task"
    with pytest.raises(Exception, match="task"):
        client.load_hepayloads(copy_path)
    client.task_name = original_task
    other_key_client, _ = _stub_client(
        bundle_dir, tmp_path / "other", monkeypatch, max_rows=2, key_set="ks-2"
    )
    with pytest.raises(Exception, match="key set"):
        other_key_client.load_hepayloads(copy_path)


def _write_he_zip(path, *, meta=None, rows=(b"ROW0",), extra=(), duplicate=None):
    import json
    import zipfile

    base_meta = {
        "schema_version": "1",
        "schema_sha256": "a" * 64,
        "key_set_id": "ks-1",
        "row_count": len(rows),
        "created_at": "2026-12-23T00:00:00+00:00",
        "task_name": "toy",
        "model_version": "v1",
    }
    if meta:
        base_meta.update(meta)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("request.json", json.dumps(base_meta))
        for index, payload in enumerate(rows):
            archive.writestr(f"row-{index:06d}.bin", payload)
            if duplicate is not None and index == 0:
                archive.writestr("request.json", json.dumps(base_meta))
        for name, payload in extra:
            archive.writestr(name, payload)
    return path


def test_read_hepayloads_refuses_malformed_truncated_and_extra_members(tmp_path):
    from hesurrogate.runtime.client import HEPayloadsError, read_hepayloads

    good = _write_he_zip(tmp_path / "good.hepayloads", rows=(b"R0", b"R1"))
    meta, payloads = read_hepayloads(good)
    assert meta["row_count"] == 2 and payloads == [b"R0", b"R1"]

    truncated = tmp_path / "truncated.hepayloads"
    truncated.write_bytes(good.read_bytes()[: max(1, good.stat().st_size // 2)])
    with pytest.raises(HEPayloadsError, match="not a readable|not a file"):
        read_hepayloads(truncated)

    with pytest.raises(HEPayloadsError, match="not a file"):
        read_hepayloads(tmp_path / "missing.hepayloads")

    missing = _write_he_zip(
        tmp_path / "missing.hepayloads", meta={"row_count": 3}, rows=(b"R0", b"R1")
    )
    with pytest.raises(HEPayloadsError, match="missing row payloads"):
        read_hepayloads(missing)

    extra = _write_he_zip(
        tmp_path / "extra.hepayloads", extra=[("notes.csv", b"plaintext,row")]
    )
    with pytest.raises(HEPayloadsError, match="members other than"):
        read_hepayloads(extra)

    dup = _write_he_zip(tmp_path / "dup.hepayloads", duplicate=True)
    with pytest.raises(HEPayloadsError, match="duplicate member"):
        read_hepayloads(dup)

    empty_row = _write_he_zip(tmp_path / "empty.hepayloads", rows=(b"",))
    with pytest.raises(HEPayloadsError, match="empty"):
        read_hepayloads(empty_row)

    bad_json = _write_he_zip(tmp_path / "badjson.hepayloads")
    with zipfile_rewrite(bad_json, "request.json", b"{not json"):
        with pytest.raises(HEPayloadsError, match="not valid JSON"):
            read_hepayloads(bad_json)

    for overrides, needle in [
        ({"row_count": 0}, "positive integer"),
        ({"row_count": True}, "positive integer"),
        ({"schema_version": "2"}, "unsupported"),
        ({"schema_sha256": "zzz"}, "schema_sha256"),
        ({"key_set_id": ""}, "key_set_id"),
        ({"created_at": ""}, "created_at"),
        ({"task_name": ""}, "task_name"),
        ({"extra_field": 1}, "unexpected fields"),
    ]:
        path = tmp_path / f"meta-{needle.split()[0]}.hepayloads"
        _write_he_zip(path, meta=overrides)
        with pytest.raises(HEPayloadsError, match=needle):
            read_hepayloads(path)

    # Build a zip with an explicit directory entry.
    import json as _json
    import zipfile as _zipfile

    with _zipfile.ZipFile(tmp_path / "folder.hepayloads", "w") as archive:
        archive.writestr("request.json", _json.dumps(
            {
                "schema_version": "1",
                "schema_sha256": "a" * 64,
                "key_set_id": "ks-1",
                "row_count": 1,
                "created_at": "now",
                "task_name": "toy",
                "model_version": "v1",
            }
        ))
        archive.writestr("row-000000.bin", b"R0")
        archive.writestr("subdir/", b"")
    with pytest.raises(HEPayloadsError, match="directories are not allowed"):
        read_hepayloads(tmp_path / "folder.hepayloads")


class zipfile_rewrite:
    """Tiny helper: rewrite one member of a zip archive in place."""

    def __init__(self, path, member, payload):
        self.path = path
        self.member = member
        self.payload = payload

    def __enter__(self):
        import zipfile

        source = zipfile.ZipFile(self.path)
        members = {name: source.read(name) for name in source.namelist()}
        source.close()
        if self.member.endswith("/"):
            return None
        members[self.member] = self.payload
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        return None

    def __exit__(self, *args):
        return False


def test_read_hepayloads_enforces_the_declared_byte_cap(tmp_path, monkeypatch):
    import hesurrogate.runtime.client.client as client_module
    from hesurrogate.runtime.client import HEPayloadsError, read_hepayloads

    path = _write_he_zip(tmp_path / "big.hepayloads", rows=(b"R0" * 100,))
    monkeypatch.setattr(client_module, "MAX_HEPAYLOAD_BYTES", 10)
    with pytest.raises(HEPayloadsError, match="uncompressed bytes"):
        read_hepayloads(path)


@pytest.mark.fhe_execute
def test_real_encrypted_batch_container_roundtrip(bundle_dir, registry, tmp_path):
    from hesurrogate.runtime.client import read_hepayloads

    X = registry["X"][:3]
    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys", max_rows=2)
    client.generate_keys()
    payloads = client.encrypt_rows(X)
    assert len(payloads) == 3
    container = tmp_path / "rows.hepayloads"
    meta = client.write_hepayloads(X, container)
    assert meta["row_count"] == 3
    loaded_meta, loaded = read_hepayloads(container)
    assert len(loaded) == 3
    assert client.load_hepayloads(container) == loaded

    server = HEModelServer(bundle_dir)
    sent: list[int] = []

    def send(request):
        sent.append(request.n_rows)
        return RemoteResponse(tuple(server.run(request.evaluation_keys, request.payloads)))

    labels = client.predict_batch(X, send, chunk_size=2)
    assert sent == [2, 1]
    np.testing.assert_array_equal(labels, registry["pipeline"].predict_simulate(X))
    expected = registry["pipeline"].predict_proba_with(X, fhe="simulate")
    probabilities = client.predict_batch(X, send, chunk_size=2, proba=True)
    np.testing.assert_allclose(probabilities, expected, atol=1e-6)
    container_values = client.decrypt(
        RemoteResponse(tuple(server.run(client.evaluation_keys(), loaded))), n_rows=3
    )
    np.testing.assert_allclose(container_values, expected, atol=1e-6)
