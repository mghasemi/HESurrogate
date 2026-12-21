"""Client SDK: schema refusals, key handling, and a real encrypted roundtrip."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hesurrogate.runtime.client import ClientError, FeatureSchemaError, HEModelClient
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
