"""Client-side calibration guardrails and PSI drift hooks (Phase G3.1, fast tier)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hesurrogate.runtime.client import (
    ClientError,
    HEModelClient,
    InputRangeError,
    PreEncryptionWarning,
)
from hesurrogate.runtime.protocol import RemoteResponse


class _StubCPUClient:
    """Minimal stand-in for Concrete's FHEModelClient (no keygen, deterministic)."""

    def __init__(self) -> None:
        self.encrypted: list[bytes] = []

    def get_serialized_evaluation_keys(self) -> bytes:
        return b"STUB-EK"

    def quantize_encrypt_serialize(self, batch) -> bytes:
        value = float(np.asarray(batch)[0, 0])
        payload = f"CT:{value:.6f}".encode()
        self.encrypted.append(payload)
        return payload

    def deserialize_decrypt_dequantize(self, payload) -> np.ndarray:
        value = float(bytes(payload).decode().split(":")[1])
        return np.array([1.0, 0.0]) if value < 0 else np.array([0.0, 1.0])


def _stub_client(bundle_dir, tmp_path, monkeypatch, **kwargs):
    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys", **kwargs)
    (tmp_path / "keys" / "ks-1").mkdir(parents=True, exist_ok=True)
    stub = _StubCPUClient()
    monkeypatch.setattr(client, "_cpu_client", lambda: stub)
    return client, stub


def test_bundle_records_calibration_profile_and_quantile_sketches(bundle_dir, registry):
    import joblib

    record = joblib.load(bundle_dir / "preprocessor.joblib")
    schema = record["schema"]
    profile = schema["calibration_profile"]
    assert profile["profile_version"] == 1
    assert profile["n_rows"] == len(registry["X"])
    assert profile["quantile_labels"] == ["p05", "p25", "p50", "p75", "p95"]
    for scope, width in (("client", 4), ("transformed", 4)):
        block = profile[scope]
        assert len(block["min"]) == width
        assert len(block["max"]) == width
        for label in profile["quantile_labels"]:
            values = block["quantiles"][label]
            assert len(values) == width
            assert all(
                block["min"][j] <= values[j] <= block["max"][j] for j in range(width)
            )
        assert all(len(edges) == 9 for edges in block["psi_edges"])
        assert all(len(ref) == 10 for ref in block["psi_reference_proportions"])
        assert all(abs(sum(ref) - 1.0) < 1e-9 for ref in block["psi_reference_proportions"])
    transformed = registry["pipeline"].calibration_inputset(registry["X"])
    np.testing.assert_allclose(profile["transformed"]["min"], transformed.min(axis=0))
    np.testing.assert_allclose(profile["transformed"]["max"], transformed.max(axis=0))
    np.testing.assert_allclose(profile["client"]["min"], registry["X"].min(axis=0))
    assert profile["inputset_fingerprint"] == registry["pipeline"].calibration_fingerprint_

    client = HEModelClient(bundle_dir, key_dir=bundle_dir.parent / "guard-health-keys")
    health = client.health()
    assert health["input_guard"] == "off"
    assert health["drift_hook"] is False
    assert health["calibration_profile"]["available"] is True
    assert health["calibration_profile"]["n_rows"] == len(registry["X"])


def test_input_guard_warn_emits_structured_warning_and_still_encrypts(
    bundle_dir, registry, tmp_path, monkeypatch
):
    client, stub = _stub_client(
        bundle_dir, tmp_path, monkeypatch, input_guard="warn"
    )
    X = registry["X"]
    X_out = X[:2].copy()
    X_out[0, 0] = client.calibration_profile["client"]["max"][0] + 5.0
    with pytest.warns(PreEncryptionWarning) as caught:
        request = client.prepare_request(X_out)
    warning = caught[0].message
    assert isinstance(warning, PreEncryptionWarning)
    report = warning.report
    assert report["event"] == "pre_encryption_range_check"
    assert report["policy"] == "warn"
    assert report["profile_available"] is True
    assert report["ok"] is False
    assert report["n_rows"] == 2
    assert report["violations"]
    json.dumps(report)  # structured report is JSON-safe
    scopes = {item["scope"] for item in report["violations"]}
    assert scopes == {"client", "transformed"}
    client_violation = next(
        item for item in report["violations"] if item["scope"] == "client"
    )
    assert client_violation["feature_index"] == 0
    assert client_violation["feature"] == "feature_0"
    assert client_violation["kind"] == "above_max"
    assert client_violation["row_indices"] == [0]
    assert client_violation["n_rows_out_of_range"] == 1
    assert client_violation["max_excess"] > 0
    # Warn mode still encrypts.
    assert request.n_rows == 2
    assert len(stub.encrypted) == 2
    assert client.last_input_report == report

    # In-range data is silent under warn mode.
    with pytest.warns(PreEncryptionWarning):
        client.transform(X_out)
    import warnings

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        client.transform(X[:2])
    assert recorded == []
    assert client.last_input_report["ok"] is True


def test_input_guard_reject_blocks_before_any_ciphertext(
    bundle_dir, registry, tmp_path, monkeypatch
):
    client, stub = _stub_client(
        bundle_dir, tmp_path, monkeypatch, input_guard="reject"
    )
    X = registry["X"]
    X_out = X[:2].copy()
    X_out[0, 0] = client.calibration_profile["client"]["max"][0] + 5.0
    with pytest.raises(InputRangeError) as exc_info:
        client.prepare_request(X_out)
    error = exc_info.value
    assert error.report["ok"] is False
    assert error.report["policy"] == "reject"
    assert error.report["violations"]
    assert client.last_input_report == error.report
    assert stub.encrypted == []  # no ciphertext produced
    with pytest.raises(InputRangeError):
        client.encrypt_rows(X_out)
    assert stub.encrypted == []
    with pytest.raises(InputRangeError):
        client.transform(X_out)
    assert client.last_input_report == error.report

    # In-range batch passes through the same reject-policy client.
    request = client.prepare_request(X[:2])
    assert request.n_rows == 2
    assert len(stub.encrypted) == 2


def test_input_guard_off_is_default_and_preserves_behaviour(bundle_dir, registry, tmp_path):
    import warnings

    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys")
    assert client.input_guard == "off"
    X_out = registry["X"][:1].copy()
    X_out[0, 0] = client.calibration_profile["client"]["max"][0] + 5.0
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        transformed = client.transform(X_out)
    assert transformed.shape == (1, 4)
    assert recorded == []
    assert client.last_input_report is None


def test_missing_calibration_profile_warns_but_does_not_crash(
    bundle_dir, registry, tmp_path
):
    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys", input_guard="warn")
    client.calibration_profile = None
    with pytest.warns(PreEncryptionWarning) as caught:
        client.transform(registry["X"][:2])
    report = caught[0].message.report
    assert report["profile_available"] is False
    assert report["violations"] == []
    assert report["ok"] is True
    assert "no calibration profile" in report["message"]
    reject_client = HEModelClient(
        bundle_dir, key_dir=tmp_path / "keys-reject", input_guard="reject"
    )
    reject_client.calibration_profile = None
    with pytest.warns(PreEncryptionWarning):
        reject_client.transform(registry["X"][:2])
    assert reject_client.last_input_report["profile_available"] is False
    health = reject_client.health()
    assert health["calibration_profile"]["available"] is False


def test_psi_drift_report_and_hooks_flag_shifted_batches_without_breaking_encryption(
    bundle_dir, registry, tmp_path, monkeypatch
):
    seen: list[dict] = []
    client, stub = _stub_client(
        bundle_dir,
        tmp_path,
        monkeypatch,
        on_drift=seen.append,
        drift_threshold=0.25,
    )
    X = registry["X"]
    baseline = client.drift_report(X)
    assert baseline["event"] == "drift"
    assert baseline["method"] == "psi"
    assert baseline["profile_available"] is True
    assert set(baseline["scopes"]) == {"client", "transformed"}
    assert len(baseline["scopes"]["client"]["psi"]) == 4
    assert baseline["scopes"]["client"]["flagged"] == []
    assert max(baseline["scopes"]["client"]["psi"]) < 1e-6

    shifted = X.copy()
    shifted[:, 0] += 10.0
    drift = client.drift_report(shifted)
    assert drift["flagged"] is True
    assert drift["ok"] is False
    assert any(
        item["scope"] == "client" and item["feature_index"] == 0
        for item in drift["flagged_features"]
    )
    assert drift["scopes"]["client"]["psi"][0] > 0.25
    assert drift["scopes"]["client"]["bands"]["significant"] >= 1

    # The hook receives the same structured report during encryption, before ciphertexts.
    events: list[dict] = []
    client.on_request = events.append
    client.transform(shifted)
    assert client.last_drift_report["flagged"] is True
    assert seen and seen[-1] == client.last_drift_report
    assert stub.encrypted == []  # transform does not encrypt

    request = client.prepare_request(shifted)
    assert request.n_rows == len(X)
    assert len(stub.encrypted) == len(X)
    assert events[-1]["drift"] is not None
    assert events[-1]["drift"]["flagged"] is True

    def broken(report):
        raise RuntimeError("drift sink down")

    client.on_drift = broken
    client.transform(X[:2])
    assert client.drift_hook_failures
    assert "drift sink down" in client.drift_hook_failures[0]["error"]
    # Inference continues after a broken drift hook.
    client.on_request = None
    assert client.transform(X[:2]).shape == (2, 4)


def test_client_validates_guardrail_arguments(bundle_dir, tmp_path):
    with pytest.raises(ClientError, match="input_guard"):
        HEModelClient(bundle_dir, key_dir=tmp_path / "a", input_guard="explode")
    with pytest.raises(ClientError, match="on_drift"):
        HEModelClient(bundle_dir, key_dir=tmp_path / "b", on_drift=42)
    with pytest.raises(ClientError, match="drift_threshold"):
        HEModelClient(bundle_dir, key_dir=tmp_path / "c", drift_threshold=-0.1)
    with pytest.raises(ClientError, match="drift_threshold"):
        HEModelClient(bundle_dir, key_dir=tmp_path / "d", drift_threshold=float("nan"))


def test_guardrails_reject_out_of_range_before_encryption_on_real_bundle_and_server(
    bundle_dir, registry, tmp_path
):
    """Integration: compiled bundle + server path; reject stops before the transport."""
    client = HEModelClient(
        bundle_dir, key_dir=tmp_path / "guard-keys", input_guard="reject"
    )
    X_out = registry["X"][:2].copy()
    X_out[0, 0] = client.calibration_profile["client"]["max"][0] + 5.0
    sent = []

    def send(request):
        sent.append(request)
        return RemoteResponse(())

    with pytest.raises(InputRangeError) as exc_info:
        client.predict(X_out, send)
    assert sent == []
    assert exc_info.value.report["violations"]
    # A schema error still takes precedence over the guard.
    bad = registry["X"][:2].copy()
    bad[0, 0] = np.nan
    with pytest.raises(Exception, match="NaN/inf"):
        client.transform(bad)
