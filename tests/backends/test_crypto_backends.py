"""Backend abstraction tests (Phase G4.1).

Fast tier: registry, capabilities, policy validation, public key-material
serialization, circuit compilation/loading and unsupported-capability errors.
Encrypted end-to-end key generation/evaluation/decryption lives in one
``fhe_execute`` test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hesurrogate.backends import (
    BackendError,
    BackendNotSupportedError,
    CompileRequest,
    ConcreteMLBackend,
    KeyMaterial,
    KeyPolicy,
    KeyPolicyError,
    KeyRequest,
    available_backends,
    get_backend,
    register_backend,
)
from hesurrogate.backends.base import BackendCapabilities, CryptoBackend
from hesurrogate.runtime.server.hybrid import KeyPolicy as HybridKeyPolicy

REPO_ROOT = Path(__file__).resolve().parents[2]


def _material(backend: ConcreteMLBackend | None = None) -> KeyMaterial:
    return KeyMaterial(
        backend="concrete-ml",
        key_id="keyset-123",
        public_key=b"public-evaluation-key-bytes",
        metadata={"bundle_dir": "/tmp/b", "key_dir": "/tmp/k", "key_set_id": "keyset-123"},
    )


def test_registry_lists_and_instantiates_concrete_backend(monkeypatch):
    available = available_backends()
    assert available["concrete-ml"] is True
    assert available["openfhe"] is True
    backend = get_backend("concrete-ml")
    assert isinstance(backend, ConcreteMLBackend)
    assert backend.capabilities().to_dict() == {
        "name": "concrete-ml",
        "ciphertext_formats": ["concrete"],
        "supports_simulation": True,
        "supports_threshold": False,
        "supports_dkg": False,
        "supports_homomorphic_add": False,
        "supports_homomorphic_scale": False,
        "supports_reencryption": False,
        "supports_encrypted_aggregation": False,
    }
    assert get_backend() is not None
    monkeypatch.setenv("HESURROGATE_CRYPTO_BACKEND", "concrete-ml")
    assert get_backend(None).name == "concrete-ml"
    monkeypatch.setenv("HESURROGATE_CRYPTO_BACKEND", "not-a-backend")
    with pytest.raises(BackendNotSupportedError, match="unknown crypto backend"):
        get_backend(None)


def test_register_backend_validates_class():
    class DummyBackend(CryptoBackend):
        name = "dummy"

        @classmethod
        def is_available(cls):
            return False

        def capabilities(self):
            return BackendCapabilities(
                name="dummy", ciphertext_formats=("dummy",), supports_simulation=True
            )

        def validate_policy(self, policy):
            return None

        def generate_key_material(self, request):
            raise NotImplementedError

        def serialize_key_material(self, keys, *, include_secret=False):
            raise NotImplementedError

        def deserialize_key_material(self, blob):
            raise NotImplementedError

        def compile_circuit(self, request):
            raise NotImplementedError

        def save_circuit(self, circuit, path):
            raise NotImplementedError

        def load_circuit(self, source):
            raise NotImplementedError

        def encrypt(self, keys, values):
            raise NotImplementedError

        def evaluate(self, circuit, ciphertexts):
            raise NotImplementedError

        def decrypt(self, keys, ciphertexts):
            raise NotImplementedError

    try:
        register_backend("dummy", DummyBackend)
        assert available_backends()["dummy"] is False
        with pytest.raises(BackendNotSupportedError, match="not installed"):
            get_backend("dummy")
    finally:
        from hesurrogate.backends import _REGISTRY

        _REGISTRY.pop("dummy", None)
    with pytest.raises(BackendError, match="non-empty"):
        register_backend("", DummyBackend)
    with pytest.raises(BackendError, match="not a CryptoBackend"):
        register_backend("bad", object)  # type: ignore[arg-type]


def test_key_policy_defaults_and_hybrid_alias():
    assert HybridKeyPolicy is KeyPolicy
    policy = KeyPolicy()
    payload = policy.to_dict()
    assert payload["backend"] == "concrete-ml"
    assert payload["allow_plaintext_key_storage"] is False
    assert payload["require_threshold"] is False
    assert payload["ttl_seconds"] == 3600.0
    assert payload["max_key_bytes"] == 512 * 1024 * 1024
    assert payload["max_total_bytes"] == 4 * 1024**3
    assert payload["max_keys"] == 1024
    assert payload["max_input_bytes"] == 16 * 1024 * 1024
    json.dumps(payload)


def test_key_policy_rejects_incompatible_backends_and_values():
    backend = ConcreteMLBackend()
    policy = KeyPolicy()
    policy.validate_backend(backend)
    with pytest.raises(KeyPolicyError, match="selects backend"):
        KeyPolicy(backend="openfhe").validate_backend(backend)
    with pytest.raises(KeyPolicyError, match="ciphertext_format"):
        KeyPolicy(ciphertext_format="bfv").validate_backend(backend)
    with pytest.raises(KeyPolicyError, match="require_threshold"):
        KeyPolicy(require_threshold=True).validate_backend(backend)
    with pytest.raises(KeyPolicyError, match="min_threshold"):
        KeyPolicy(min_threshold=0).validate_values()
    with pytest.raises(KeyPolicyError, match="max_participants"):
        KeyPolicy(max_participants=0).validate_values()
    with pytest.raises(KeyPolicyError, match="cannot exceed"):
        KeyPolicy(min_threshold=4, max_participants=2).validate_values()
    with pytest.raises(KeyPolicyError, match="ttl_seconds"):
        KeyPolicy(ttl_seconds=-1).validate_values()
    with pytest.raises(KeyPolicyError):
        KeyPolicy(backend="other").validate_backend(backend)
    with pytest.raises(KeyPolicyError):
        ConcreteMLBackend(policy=KeyPolicy(require_threshold=True))
    with pytest.raises(KeyPolicyError, match="ciphertext_format"):
        ConcreteMLBackend(policy=KeyPolicy(ciphertext_format="tfhe-rs"))


def test_key_policy_validates_key_requests():
    backend = ConcreteMLBackend()
    caps = backend.capabilities()
    policy = KeyPolicy()
    policy.check_key_request(KeyRequest(), caps)
    policy.check_key_request(KeyRequest(context={"bundle_dir": "/tmp/b"}), caps)
    with pytest.raises(KeyPolicyError, match="participants"):
        policy.check_key_request(KeyRequest(participants=0), caps)
    with pytest.raises(BackendNotSupportedError, match="participants"):
        policy.check_key_request(KeyRequest(participants=2), caps)
    with pytest.raises(BackendNotSupportedError, match="threshold"):
        policy.check_key_request(KeyRequest(participants=2, threshold=1), caps)
    with pytest.raises(KeyPolicyError, match="threshold"):
        policy.check_key_request(KeyRequest(threshold=3), caps)
    with pytest.raises(KeyPolicyError, match="max_participants"):
        KeyPolicy(max_participants=1).check_key_request(KeyRequest(participants=2), caps)
    with pytest.raises(KeyPolicyError, match="plaintext"):
        policy.check_key_request(
            KeyRequest(options={"key_storage": "plaintext"}), caps
        )
    KeyPolicy(allow_plaintext_key_storage=True).check_key_request(
        KeyRequest(options={"key_storage": "plaintext"}), caps
    )
    with pytest.raises(KeyPolicyError, match="key_storage"):
        policy.check_key_request(KeyRequest(options={"key_storage": "bogus"}), caps)
    with pytest.raises(KeyPolicyError, match="require_threshold"):
        KeyPolicy(require_threshold=True).check_key_request(KeyRequest(), caps)
    with pytest.raises(KeyPolicyError, match="require_threshold"):
        KeyPolicy(require_threshold=True).check_key_request(
            KeyRequest(threshold=None), caps
        )


def test_public_key_material_serialization_roundtrip():
    backend = ConcreteMLBackend()
    keys = _material(backend)
    blob = backend.serialize_key_material(keys)
    payload = json.loads(blob)
    assert payload["schema"] == "hesurrogate-crypto-key-material/1"
    assert payload["backend"] == "concrete-ml"
    assert payload["key_id"] == "keyset-123"
    assert "secret" not in payload
    loaded = backend.deserialize_key_material(blob)
    assert loaded.backend == "concrete-ml"
    assert loaded.key_id == "keyset-123"
    assert loaded.public_key == keys.public_key
    assert loaded.metadata == keys.metadata
    assert loaded.secret_key is None and loaded.private is None
    with pytest.raises(BackendNotSupportedError, match="private key"):
        backend.serialize_key_material(keys, include_secret=True)
    with pytest.raises(BackendError, match="belongs to backend"):
        backend.serialize_key_material(
            KeyMaterial(backend="openfhe", key_id="x", public_key=b"y")
        )
    with pytest.raises(BackendError, match="belongs to backend"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-crypto-key-material/1","backend":"openfhe",'
            b'"key_id":"k","public_key":"eQ==","metadata":{}}'
        )
    with pytest.raises(Exception, match="valid JSON"):
        backend.deserialize_key_material(b"not-json")
    with pytest.raises(Exception, match="exactly keys"):
        backend.deserialize_key_material(b"{}")
    with pytest.raises(Exception, match="schema"):
        backend.deserialize_key_material(
            b'{"schema":"bad","backend":"concrete-ml","key_id":"k",'
            b'"public_key":"eQ==","metadata":{}}'
        )
    with pytest.raises(Exception, match="base64"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-crypto-key-material/1","backend":"concrete-ml",'
            b'"key_id":"k","public_key":"!!!","metadata":{}}'
        )
    with pytest.raises(Exception, match="key_id"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-crypto-key-material/1","backend":"concrete-ml",'
            b'"key_id":"","public_key":"eQ==","metadata":{}}'
        )
    with pytest.raises(Exception, match="metadata"):
        backend.deserialize_key_material(
            b'{"schema":"hesurrogate-crypto-key-material/1","backend":"concrete-ml",'
            b'"key_id":"k","public_key":"eQ==","metadata":[]}'
        )
    with pytest.raises(Exception, match="JSON-safe"):
        backend.serialize_key_material(
            KeyMaterial(
                backend="concrete-ml",
                key_id="k",
                public_key=b"x",
                metadata={"object": object()},
            )
        )


def test_unsupported_capabilities_raise_clean_errors():
    backend = ConcreteMLBackend()
    keys = _material(backend)
    from hesurrogate.backends import CiphertextBatch

    batch = CiphertextBatch(backend="concrete-ml", payloads=[b"x"])
    with pytest.raises(BackendNotSupportedError, match="re-encryption"):
        backend.reencrypt(batch, b"target")
    with pytest.raises(BackendNotSupportedError, match="homomorphic addition"):
        backend.homomorphic_add([batch])
    with pytest.raises(BackendNotSupportedError, match="scalar multiplication"):
        backend.homomorphic_scale(batch, 0.5)
    with pytest.raises(BackendNotSupportedError, match="threshold decryption shares"):
        backend.threshold_decrypt_share(keys, batch)
    with pytest.raises(BackendNotSupportedError, match="threshold decryption"):
        backend.combine_decryption_shares([b"a", b"b"])
    with pytest.raises(BackendNotSupportedError, match="single-key"):
        backend.generate_key_material(
            KeyRequest(
                participants=2,
                threshold=1,
                context={"bundle_dir": "/tmp/missing"},
            )
        )
    with pytest.raises(BackendError, match="bundle_dir or a compiled circuit"):
        backend.generate_key_material(KeyRequest())
    with pytest.raises(BackendError, match="bundle directory does not exist"):
        backend.generate_key_material(KeyRequest(context={"bundle_dir": "/tmp/missing"}))


def test_compile_save_load_circuit(tmp_path, registry):
    backend = ConcreteMLBackend()
    destination = tmp_path / "m.hebundle"
    circuit = backend.compile_circuit(
        CompileRequest(
            model=registry["pipeline"],
            X_calibration=registry["X"],
            options={
                "task_name": "backend-toy",
                "metrics": {"accuracy": 0.9},
                "bundle_dir": destination,
            },
        )
    )
    assert circuit.backend == "concrete-ml"
    assert circuit.bundle_dir == destination
    assert circuit.metadata["task_name"] == "backend-toy"
    assert circuit.metadata["ciphertext_format"] == "concrete"
    assert (destination / "client.zip").is_file()
    assert (destination / "server.zip").is_file()
    assert (destination / "manifest.json").is_file() or list(destination.glob("*.manifest.json"))
    saved = backend.save_circuit(circuit, tmp_path / "copy.hebundle")
    loaded = backend.load_circuit(saved)
    assert loaded.backend == "concrete-ml"
    assert loaded.bundle_dir == saved
    assert loaded.metadata["task_name"] == "backend-toy"
    assert loaded.metadata["ciphertext_format"] == "concrete"
    assert loaded.metadata["artifact_bytes"]["client.zip"] > 0
    assert loaded.metadata["artifact_bytes"]["server.zip"] > 0
    with pytest.raises(BackendError, match="already exists"):
        backend.save_circuit(circuit, saved)
    with pytest.raises(BackendError, match="not a bundle directory"):
        backend.load_circuit(tmp_path / "missing")
    with pytest.raises(BackendError, match="expects a fitted SplitFHEPipeline"):
        backend.compile_circuit(CompileRequest(model=object(), X_calibration=registry["X"]))
    # Temporary compiled circuit cleanup path
    temp_circuit = backend.compile_circuit(
        CompileRequest(
            model=registry["pipeline"],
            X_calibration=registry["X"],
            options={"task_name": "backend-temp"},
        )
    )
    temp_root = temp_circuit.cleanup_path
    assert temp_root is not None and temp_root.is_dir()
    temp_circuit.close()
    assert not temp_root.exists()


def test_circuit_roundtrip_errors(tmp_path):
    backend = ConcreteMLBackend()
    with pytest.raises(BackendError, match="not a bundle directory"):
        backend.load_circuit(tmp_path / "does-not-exist")


def test_evaluate_requires_public_key_and_matching_backend(tmp_path, registry):
    backend = ConcreteMLBackend()
    destination = tmp_path / "m.hebundle"
    circuit = backend.compile_circuit(
        CompileRequest(
            model=registry["pipeline"],
            X_calibration=registry["X"],
            options={"task_name": "backend-toy", "bundle_dir": destination},
        )
    )
    from hesurrogate.backends import CiphertextBatch

    with pytest.raises(BackendError, match="belongs to backend"):
        backend.evaluate(circuit, CiphertextBatch(backend="openfhe", payloads=[b"x"]))
    with pytest.raises(BackendError, match="public/evaluation key"):
        backend.evaluate(
            circuit, CiphertextBatch(backend="concrete-ml", payloads=[b"x"])
        )
    with pytest.raises(BackendError, match="belongs to backend"):
        backend.decrypt(_material(backend), CiphertextBatch(backend="openfhe", payloads=[b"x"]))
    with pytest.raises(BackendError, match="empty ciphertext batch"):
        backend.decrypt(_material(backend), CiphertextBatch(backend="concrete-ml", payloads=[]))


def test_backend_modules_import_without_concrete_or_torch():
    code = (
        "import sys\n"
        "import hesurrogate.backends\n"
        "import hesurrogate.runtime.client\n"
        "import hesurrogate.runtime.server\n"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('concrete','torch','openfhe')]\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.mark.fhe_execute
def test_backend_end_to_end_encrypt_evaluate_decrypt(tmp_path, registry):
    kek = os.urandom(32)
    backend = ConcreteMLBackend(kek=kek)
    circuit = backend.compile_circuit(
        CompileRequest(
            model=registry["pipeline"],
            X_calibration=registry["X"],
            options={"task_name": "backend-e2e"},
        )
    )
    key_dir = tmp_path / "client-keys"
    keys = backend.generate_key_material(
        KeyRequest(context={"circuit": circuit, "key_dir": key_dir})
    )
    assert keys.backend == "concrete-ml"
    assert keys.key_id
    assert len(keys.public_key) > 0
    assert keys.metadata["key_dir"] == str(key_dir)
    assert keys.metadata["key_storage"] == "encrypted"
    assert "seed" not in json.dumps(keys.metadata).lower()
    blob = backend.serialize_key_material(keys)
    public = backend.deserialize_key_material(blob)
    assert public.public_key == keys.public_key
    assert public.private is None
    # A fresh backend with the same KEK can use the public descriptor + keystore.
    other = ConcreteMLBackend(kek=kek)
    X = registry["X"][:3]
    batch = other.encrypt(public, X)
    assert batch.backend == "concrete-ml"
    assert batch.n_rows == 3
    assert batch.public_key
    result = backend.evaluate(circuit, batch)
    assert result.n_rows == 3
    decrypted = other.decrypt(public, result)
    assert decrypted.shape[0] == 3
    simulated = registry["pipeline"].predict_proba_with(X, fhe="simulate")
    if simulated.ndim == 1:
        simulated = np.asarray(simulated).reshape(1, -1)
    # The backend returns the same circuit outputs as the runtime server path.
    assert decrypted.shape == simulated.shape
    np.testing.assert_allclose(decrypted, simulated, atol=0.05, rtol=0.05)
    # Unsupported key generation for a non-existent bundle fails cleanly.
    with pytest.raises(BackendError, match="does not exist"):
        backend.generate_key_material(
            KeyRequest(context={"bundle_dir": tmp_path / "missing"})
        )
    circuit.close()
