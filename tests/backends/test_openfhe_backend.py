"""OpenFHE threshold backend tests (Phase G4.2).

Fast tier: registry, capabilities, policy validation, key-material serialization
schema and unsupported-operation errors (no OpenFHE key generation).
Tier 2 (``fhe_execute``): real CKKS/BFV DKG, homomorphic addition/scaling,
threshold collective decryption and key-material reload.
"""

from __future__ import annotations

import base64
import json
import sys

import numpy as np
import pytest

from hesurrogate.backends import (
    BackendError,
    BackendNotSupportedError,
    CiphertextBatch,
    CompileRequest,
    KeyMaterial,
    KeyMaterialError,
    KeyPolicy,
    KeyPolicyError,
    KeyRequest,
    OpenFHEBackend,
    get_backend,
)
from hesurrogate.backends.openfhe import (
    KEY_MATERIAL_SCHEMA,
    PUBLIC_CONTEXT_SCHEMA,
    SHARE_SCHEMA,
)

requires_openfhe = pytest.mark.skipif(
    not OpenFHEBackend.is_available(), reason="optional openfhe wheel is not installed"
)


def _public_envelope(key_id: str = "key-1") -> bytes:
    payload = {
        "schema": PUBLIC_CONTEXT_SCHEMA,
        "backend": "openfhe",
        "scheme": "CKKS",
        "key_id": key_id,
        "config": {"scheme": "CKKS", "batch_size": 8},
        "crypto_context": base64.b64encode(b"context-bytes").decode("ascii"),
        "public_key": base64.b64encode(b"public-key-bytes").decode("ascii"),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _material(secret: bytes | None = b"secret-share") -> KeyMaterial:
    return KeyMaterial(
        backend="openfhe",
        key_id="key-1",
        public_key=_public_envelope(),
        metadata={"scheme": "CKKS", "participants": 3, "threshold": 3, "party_id": 0},
        secret_key=secret,
    )


def test_openfhe_registry_and_capabilities(monkeypatch):
    backend = get_backend("openfhe")
    assert isinstance(backend, OpenFHEBackend)
    assert backend.scheme == "CKKS"
    assert backend.ciphertext_format == "CKKS"
    assert OpenFHEBackend.optional_extra == "openfhe"
    assert get_backend("openfhe", scheme="BFV").scheme == "BFV"
    assert backend.capabilities().to_dict() == {
        "name": "openfhe",
        "ciphertext_formats": ["CKKS", "BFV"],
        "supports_simulation": False,
        "supports_threshold": True,
        "supports_dkg": True,
        "supports_homomorphic_add": True,
        "supports_homomorphic_scale": True,
        "supports_reencryption": False,
        "supports_encrypted_aggregation": True,
    }
    monkeypatch.setattr(OpenFHEBackend, "is_available", classmethod(lambda cls: False))
    with pytest.raises(BackendNotSupportedError, match=r"hesurrogate\[openfhe\]"):
        get_backend("openfhe")


def test_openfhe_constructor_and_policy_validation():
    for scheme in ("CKKS", "BFV", "ckks", "bfv"):
        backend = OpenFHEBackend(scheme=scheme)
        assert backend.scheme == scheme.upper()
    with pytest.raises(BackendError, match="scheme"):
        OpenFHEBackend(scheme="BGV")
    with pytest.raises(BackendError, match="batch_size"):
        OpenFHEBackend(batch_size=0)
    with pytest.raises(BackendError, match="multiplicative_depth"):
        OpenFHEBackend(multiplicative_depth=-1)
    healthy = OpenFHEBackend(policy=KeyPolicy(backend="openfhe", ciphertext_format="CKKS"))
    assert healthy.policy.backend == "openfhe"
    threshold_policy = KeyPolicy(
        backend="openfhe",
        ciphertext_format="BFV",
        require_threshold=True,
        min_threshold=2,
        max_participants=8,
    )
    OpenFHEBackend(scheme="BFV", policy=threshold_policy).validate_policy(threshold_policy)
    with pytest.raises(KeyPolicyError, match="selects backend"):
        OpenFHEBackend(policy=KeyPolicy(backend="concrete-ml"))
    with pytest.raises(KeyPolicyError, match="ciphertext_format"):
        OpenFHEBackend(scheme="CKKS", policy=KeyPolicy(backend="openfhe", ciphertext_format="BFV"))
    with pytest.raises(KeyPolicyError, match="ciphertext_format"):
        OpenFHEBackend(policy=KeyPolicy(backend="openfhe", ciphertext_format="concrete"))
    backend = OpenFHEBackend()
    caps = backend.capabilities()
    threshold_policy.check_key_request(KeyRequest(participants=3, threshold=2), caps)
    with pytest.raises(KeyPolicyError, match="threshold"):
        threshold_policy.check_key_request(KeyRequest(participants=3, threshold=4), caps)
    with pytest.raises(KeyPolicyError, match="plaintext"):
        KeyPolicy(backend="openfhe").check_key_request(
            KeyRequest(participants=2, threshold=2, options={"key_storage": "plaintext"}),
            caps,
        )


def test_openfhe_public_key_material_serialization_and_export():
    backend = OpenFHEBackend()
    keys = _material()
    blob = backend.serialize_key_material(keys)
    payload = json.loads(blob)
    assert payload["schema"] == KEY_MATERIAL_SCHEMA
    assert payload["backend"] == "openfhe"
    assert payload["key_id"] == "key-1"
    assert "secret_key" not in payload
    loaded = backend.deserialize_key_material(blob)
    assert loaded.backend == "openfhe"
    assert loaded.key_id == "key-1"
    assert loaded.public_key == keys.public_key
    assert loaded.metadata == keys.metadata
    assert loaded.secret_key is None and loaded.private is None
    secret_blob = backend.serialize_key_material(keys, include_secret=True)
    assert "secret_key" in json.loads(secret_blob)
    with_secret = backend.deserialize_key_material(secret_blob)
    assert with_secret.secret_key == keys.secret_key
    assert backend.export_public_context(keys) == keys.public_key
    with pytest.raises(KeyMaterialError, match="no secret share"):
        backend.serialize_key_material(_material(secret=None), include_secret=True)
    with pytest.raises(BackendError, match="belongs to backend"):
        backend.serialize_key_material(
            KeyMaterial(backend="concrete-ml", key_id="k", public_key=b"{}")
        )
    with pytest.raises(BackendError, match="belongs to backend"):
        backend.export_public_context(
            KeyMaterial(backend="concrete-ml", key_id="k", public_key=b"{}")
        )
    with pytest.raises(KeyMaterialError, match="valid JSON"):
        backend.deserialize_key_material(b"not-json")
    with pytest.raises(KeyMaterialError, match="keys must be"):
        backend.deserialize_key_material(b"{}")
    with pytest.raises(KeyMaterialError, match="schema"):
        backend.deserialize_key_material(
            b'{"schema":"bad","backend":"openfhe","key_id":"k",'
            b'"public_key":"eA==","metadata":{}}'
        )
    with pytest.raises(KeyMaterialError, match="belongs to backend"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-openfhe-key-material/1","backend":"concrete-ml",'
            b'"key_id":"k","public_key":"eA==","metadata":{}}'
        )
    with pytest.raises(KeyMaterialError, match="key_id"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-openfhe-key-material/1","backend":"openfhe",'
            b'"key_id":"","public_key":"eA==","metadata":{}}'
        )
    with pytest.raises(KeyMaterialError, match="base64"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-openfhe-key-material/1","backend":"openfhe",'
            b'"key_id":"k","public_key":"!!!","metadata":{}}'
        )
    with pytest.raises(KeyMaterialError, match="metadata"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-openfhe-key-material/1","backend":"openfhe",'
            b'"key_id":"k","public_key":"eA==","metadata":[]}'
        )
    with pytest.raises(KeyMaterialError, match="JSON-safe"):
        backend.serialize_key_material(
            KeyMaterial(
                backend="openfhe",
                key_id="k",
                public_key=_public_envelope(),
                metadata={"bad": object()},
            )
        )
    bad_public = dict(json.loads(_public_envelope()))
    bad_public["schema"] = "wrong"
    with pytest.raises(KeyMaterialError, match="schema"):
        backend.export_public_context(
            KeyMaterial(backend="openfhe", key_id="k", public_key=json.dumps(bad_public).encode())
        )
    with pytest.raises(KeyMaterialError, match="exactly keys"):
        backend.export_public_context(
            KeyMaterial(backend="openfhe", key_id="k", public_key=b"{}")
        )


def test_openfhe_unsupported_operations_and_missing_dependency(monkeypatch):
    backend = OpenFHEBackend()
    circuit = backend.capabilities()
    assert circuit.supports_simulation is False
    with pytest.raises(BackendNotSupportedError, match="compile scikit-learn"):
        backend.compile_circuit(
            CompileRequest(model=object(), X_calibration=np.zeros((2, 2)))
        )
    with pytest.raises(BackendNotSupportedError, match="persist model circuits"):
        backend.save_circuit(circuit, "/tmp/x")  # type: ignore[arg-type]
    with pytest.raises(BackendNotSupportedError, match="load model circuits"):
        backend.load_circuit("/tmp/x")
    with pytest.raises(BackendNotSupportedError, match="homomorphic_add"):
        backend.evaluate(circuit, CiphertextBatch(backend="openfhe", payloads=[b"x"]))
    batch = CiphertextBatch(backend="openfhe", payloads=[b"x"])
    with pytest.raises(BackendNotSupportedError, match="re-encryption"):
        backend.reencrypt(batch, b"public")
    with pytest.raises(BackendError, match="at least one ciphertext batch"):
        backend.homomorphic_add([])
    metadata = {
        "scheme": "CKKS",
        "key_id": "k",
        "n_values": 3,
        "input_ndim": 1,
        "n_rows": 1,
    }
    empty = CiphertextBatch(backend="openfhe", payloads=[], metadata=metadata)
    with pytest.raises(BackendError, match="empty ciphertext batch"):
        backend.decrypt(_material(), empty)
    multi = CiphertextBatch(backend="openfhe", payloads=[b"x"], metadata=metadata)
    with pytest.raises(BackendNotSupportedError, match="threshold key"):
        backend.decrypt(_material(), multi)
    single = _material()
    single.metadata = {"scheme": "CKKS", "participants": 1, "threshold": 1, "party_id": 0}
    with pytest.raises(BackendNotSupportedError, match="multi-party key"):
        backend.threshold_decrypt_share(single, multi)
    with pytest.raises(BackendError, match="at least one decryption share"):
        backend.combine_decryption_shares([])
    # Missing optional dependency names the extra instead of leaking bare ImportError.
    monkeypatch.setitem(sys.modules, "openfhe", None)
    with pytest.raises(BackendError, match=r"hesurrogate\[openfhe\]"):
        backend.generate_key_material(KeyRequest())


@requires_openfhe
@pytest.mark.fhe_execute
def test_ckks_dkg_weighted_aggregation_and_collective_decryption():
    backend = OpenFHEBackend(scheme="CKKS", batch_size=8, multiplicative_depth=2)
    policy = KeyPolicy(
        backend="openfhe",
        ciphertext_format="CKKS",
        require_threshold=True,
        min_threshold=2,
        max_participants=8,
    )
    backend.validate_policy(policy)
    parties = backend.dkg_session(KeyRequest(participants=3, threshold=3))
    assert len(parties) == 3
    assert {party.metadata["party_id"] for party in parties} == {0, 1, 2}
    assert all(party.metadata["lead"] is (party.metadata["party_id"] == 0) for party in parties)
    assert all(party.metadata["participants"] == 3 for party in parties)
    assert len({party.key_id for party in parties}) == 1
    assert len({party.public_key for party in parties}) == 1
    assert len({party.secret_key for party in parties}) == 3
    assert backend.export_public_context(parties[0]) == parties[0].public_key
    public_blob = backend.serialize_key_material(parties[1])
    assert b"secret_key" not in public_blob
    assert backend.deserialize_key_material(public_blob).secret_key is None
    secret_blob = backend.serialize_key_material(parties[1], include_secret=True)
    loaded_party = backend.deserialize_key_material(secret_blob)
    assert loaded_party.secret_key == parties[1].secret_key
    vectors = [
        np.array([1.0, 2.0, 3.0]),
        np.array([10.0, 20.0, 30.0]),
        np.array([100.0, 200.0, 300.0]),
    ]
    weights = [0.2, 0.3, 0.5]
    batches = [backend.encrypt(parties[i], vectors[i]) for i in range(3)]
    assert all(batch.backend == "openfhe" and batch.n_rows == 1 for batch in batches)
    scaled = [
        backend.homomorphic_scale(batch, weight)
        for batch, weight in zip(batches, weights, strict=True)
    ]
    aggregate = backend.homomorphic_add(scaled)
    expected = sum(weight * vector for weight, vector in zip(weights, vectors, strict=True))
    shares = [backend.threshold_decrypt_share(party, aggregate) for party in parties]
    for share in shares:
        payload = json.loads(share)
        assert payload["schema"] == SHARE_SCHEMA and payload["backend"] == "openfhe"
        assert "secret" not in payload
    decrypted = backend.combine_decryption_shares(shares)
    assert decrypted.shape == (3,)
    np.testing.assert_allclose(decrypted, expected, atol=1e-2)
    # Lead share in non-first position and a reloaded share from fresh material still fuse.
    reordered = [shares[2], shares[0], shares[1]]
    np.testing.assert_allclose(backend.combine_decryption_shares(reordered), expected, atol=1e-2)
    fresh = OpenFHEBackend(scheme="CKKS", batch_size=8, multiplicative_depth=2)
    fresh_share = fresh.threshold_decrypt_share(
        fresh.deserialize_key_material(secret_blob), aggregate
    )
    combined = fresh.combine_decryption_shares([shares[0], fresh_share, shares[2]])
    np.testing.assert_allclose(combined, expected, atol=1e-2)
    # Full-threshold policy: fewer shares, duplicate party and t-of-n requests are refused.
    with pytest.raises(BackendNotSupportedError, match="3 party shares are required"):
        backend.combine_decryption_shares(shares[:2])
    with pytest.raises(BackendError, match="duplicate decryption share"):
        backend.combine_decryption_shares([shares[0], shares[0], shares[2]])
    with pytest.raises(BackendNotSupportedError, match="threshold must equal participants"):
        backend.dkg_session(KeyRequest(participants=3, threshold=2))
    # Convenience session API returns the lead material plus all party handles.
    lead = backend.generate_key_material(KeyRequest(participants=3, threshold=3))
    assert lead.metadata["party_id"] == 0 and lead.metadata["participants"] == 3
    all_parties = backend.dkg_party_materials(lead)
    assert len(all_parties) == 3
    assert len({party.secret_key for party in all_parties}) == 3
    with pytest.raises(BackendError, match="neither a DKG session nor a party material"):
        backend.dkg_party_materials(backend.deserialize_key_material(public_blob))


@requires_openfhe
@pytest.mark.fhe_execute
def test_bfv_exact_integer_aggregation_and_type_guards():
    backend = OpenFHEBackend(scheme="BFV", batch_size=8, multiplicative_depth=2)
    parties = backend.dkg_session(KeyRequest(participants=3))
    assert all(party.metadata["threshold"] == 3 for party in parties)
    vectors = [np.array([1, 2, 3]), np.array([10, 20, 30]), np.array([100, 200, 300])]
    weights = [2, 3, 5]
    batches = [backend.encrypt(parties[i], vectors[i]) for i in range(3)]
    scaled = [
        backend.homomorphic_scale(batch, weight)
        for batch, weight in zip(batches, weights, strict=True)
    ]
    aggregate = backend.homomorphic_add(scaled)
    shares = [backend.threshold_decrypt_share(party, aggregate) for party in parties]
    decrypted = backend.combine_decryption_shares(shares)
    np.testing.assert_array_equal(decrypted, np.array([532.0, 1064.0, 1596.0]))
    with pytest.raises(BackendError, match="integer scalar"):
        backend.homomorphic_scale(batches[0], 0.5)
    with pytest.raises(BackendError, match="integer-valued"):
        backend.encrypt(parties[0], np.array([1.5, 2.5, 3.5]))
    with pytest.raises(BackendError, match="batch_size"):
        backend.encrypt(parties[0], np.arange(9))
    with pytest.raises(BackendError, match="1-D or 2-D"):
        backend.encrypt(parties[0], np.zeros((2, 2, 2)))
    with pytest.raises(BackendError, match="empty value batch"):
        backend.encrypt(parties[0], [])
    # A single-party BFV key round-trips exact integers too.
    single = backend.generate_key_material(KeyRequest())
    roundtrip = backend.decrypt(single, backend.encrypt(single, np.array([7, 8, 9])))
    np.testing.assert_array_equal(roundtrip, np.array([7.0, 8.0, 9.0]))
    with pytest.raises(BackendNotSupportedError, match="use decrypt\\(\\)"):
        backend.threshold_decrypt_share(single, backend.encrypt(parties[0], vectors[0]))


@requires_openfhe
@pytest.mark.fhe_execute
def test_ckks_single_key_roundtrip_and_batch_rejections():
    backend = OpenFHEBackend(scheme="CKKS", batch_size=4, multiplicative_depth=1)
    keys = backend.generate_key_material(KeyRequest())
    assert keys.metadata["participants"] == 1
    batch = backend.encrypt(keys, np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert batch.n_rows == 2
    decrypted = backend.decrypt(keys, batch)
    np.testing.assert_allclose(decrypted, np.array([[1.0, 2.0], [3.0, 4.0]]), atol=1e-4)
    with pytest.raises(BackendError, match="batch_size"):
        backend.encrypt(keys, np.arange(5, dtype=float))
    with pytest.raises(BackendError, match="finite"):
        backend.encrypt(keys, np.array([1.0, np.nan]))
    with pytest.raises(BackendError, match="numeric scalar"):
        backend.homomorphic_scale(batch, "two")  # type: ignore[arg-type]
    with pytest.raises(BackendError, match="finite scalar"):
        backend.homomorphic_scale(batch, float("inf"))
    with pytest.raises(BackendError, match="belongs to backend"):
        backend.encrypt(
            KeyMaterial(backend="concrete-ml", key_id="k", public_key=keys.public_key),
            np.array([1.0]),
        )
    # A wrong public-context envelope is rejected by the parser too.
    bad = KeyMaterial(backend="openfhe", key_id="k", public_key=b"{}")
    with pytest.raises(KeyMaterialError, match="exactly keys"):
        backend.encrypt(bad, np.array([1.0]))
