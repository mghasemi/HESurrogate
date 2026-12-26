"""Client-side encrypted key storage and keygen-seed policy (Phase G3.2)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from hesurrogate.runtime.client import (
    HEModelClient,
    KeygenSeedError,
    KeyStorageError,
)
from hesurrogate.runtime.client.key_storage import KeygenSeedError as SeedError
from hesurrogate.runtime.client.key_storage import KeyStorageError as StorageError
from hesurrogate.runtime.client.key_storage import (
    KeyStore,
    environment_mode,
    resolve_keygen_seeds,
)
from hesurrogate.runtime.protocol import RemoteResponse
from hesurrogate.runtime.server import HEModelServer


def _synthetic_work(store: KeyStore, key_set_id: str = "ks-synthetic") -> Path:
    work = store.new_work_dir()
    target = work / key_set_id
    target.mkdir(mode=0o700)
    (target / "secretKey_0").write_bytes(b"SYNTHETIC-SECRET-KEY-MATERIAL")
    (target / "pbsKey_0").write_bytes(b"SYNTHETIC-PBS-EVALUATION-KEY")
    return work


def _synthetic_store(key_dir: Path, **kwargs) -> KeyStore:
    options = {"task_name": "toy", "model_version": "v1", **kwargs}
    return KeyStore(key_dir, **options)


def _save_synthetic(store: KeyStore, *, key_set_id="ks-synthetic", keygen=None) -> str:
    work = _synthetic_work(store, key_set_id)
    try:
        store.save_encrypted_from_work(
            work,
            keygen=keygen
            or {"secret_seed": 11, "encryption_seed": 22, "seed_source": "test-fixed"},
            evaluation_key_sha256="a" * 64,
        )
    finally:
        store.cleanup_work_dir(work)
    return key_set_id


def _clear_keygen_env(monkeypatch) -> None:
    for name in (
        "HESURROGATE_MODE",
        "HESURROGATE_ENV",
        "HESURROGATE_KEY_KEK",
        "HESURROGATE_KEY_KEK_FILE",
        "PYTEST_CURRENT_TEST",
    ):
        monkeypatch.delenv(name, raising=False)


# ------------------------------------------------------------------ KeyStore
def test_keystore_envelope_roundtrip_hides_secrets_and_cleans_workdirs(tmp_path):
    key_dir = tmp_path / "keys"
    kek = os.urandom(32)
    store = _synthetic_store(key_dir, kek=kek)
    key_set_id = _save_synthetic(store, keygen={"secret_seed": 987, "encryption_seed": 654,
                                                "seed_source": "os-entropy-128bit"})
    assert key_set_id == "ks-synthetic"
    assert sorted(path.name for path in key_dir.iterdir()) == ["keys.enc", "keystore.json"]
    assert stat.S_IMODE(key_dir.stat().st_mode) == 0o700
    for name in ("keys.enc", "keystore.json"):
        assert stat.S_IMODE((key_dir / name).stat().st_mode) == 0o600
    meta_text = (key_dir / "keystore.json").read_text(encoding="utf-8")
    meta = json.loads(meta_text)
    assert meta["schema"] == "hesurrogate-keystore/1"
    assert meta["cipher"] == "AES-256-GCM"
    assert meta["key_set_id"] == "ks-synthetic"
    assert meta["kek_source"] == "raw"
    assert meta["files"] == [
        {
            "path": "pbsKey_0",
            "bytes": len(b"SYNTHETIC-PBS-EVALUATION-KEY"),
            "sha256": hashlib.sha256(b"SYNTHETIC-PBS-EVALUATION-KEY").hexdigest(),
        },
        {
            "path": "secretKey_0",
            "bytes": len(b"SYNTHETIC-SECRET-KEY-MATERIAL"),
            "sha256": hashlib.sha256(b"SYNTHETIC-SECRET-KEY-MATERIAL").hexdigest(),
        },
    ]
    assert "secret_seed" not in meta_text and "encryption_seed" not in meta_text
    blob = (key_dir / "keys.enc").read_bytes()
    assert b"SYNTHETIC" not in blob
    assert b"secretKey_0" not in blob
    assert store.key_set_id == "ks-synthetic"
    health = store.health()
    assert health["encrypted_at_rest"] is True
    assert health["keystore_present"] is True
    assert health["backend"] == "aes-256-gcm-envelope"
    assert "secret_seed" not in json.dumps(health)

    work, loaded_meta, eval_sha = store.load_encrypted()
    try:
        assert loaded_meta["keygen"] == {
            "secret_seed": 987,
            "encryption_seed": 654,
            "seed_source": "os-entropy-128bit",
        }
        assert eval_sha == "a" * 64
        restored = work / "ks-synthetic"
        assert (restored / "secretKey_0").read_bytes() == b"SYNTHETIC-SECRET-KEY-MATERIAL"
        assert (restored / "pbsKey_0").read_bytes() == b"SYNTHETIC-PBS-EVALUATION-KEY"
        assert stat.S_IMODE((restored / "secretKey_0").stat().st_mode) == 0o600
    finally:
        store.cleanup_work_dir(work)
    assert not work.exists()
    assert not any(path.exists() for path in store._work_dirs)


def test_keystore_rejects_wrong_kek_tampering_and_bad_kdf(tmp_path):
    key_dir = tmp_path / "keys"
    kek = os.urandom(32)
    store = _synthetic_store(key_dir, kek=kek)
    _save_synthetic(store)
    wrong = _synthetic_store(key_dir, kek=os.urandom(32))
    with pytest.raises(StorageError, match="unlock|decrypt|unwrap"):
        wrong.load_encrypted()
    # Wrong passphrase on a raw-KEK metadata is refused with a clear message.
    passphrase_store = _synthetic_store(key_dir, key_passphrase="secret")
    with pytest.raises(StorageError, match="KEK|unlock|decrypt|unwrap"):
        passphrase_store.load_encrypted()
    # Blob tamper is caught by the SHA-256 recorded in metadata.
    blob = key_dir / "keys.enc"
    original = blob.read_bytes()
    blob.write_bytes(bytes([original[0] ^ 0xFF]) + original[1:])
    with pytest.raises(StorageError, match="checksum mismatch"):
        store.load_encrypted()
    blob.write_bytes(original)
    # Ciphertext tamper with matching hash still fails AES-GCM authentication.
    meta = json.loads((key_dir / "keystore.json").read_text(encoding="utf-8"))
    tampered = bytearray(original)
    tampered[-1] ^= 0x01
    blob.write_bytes(bytes(tampered))
    meta["blob_sha256"] = hashlib.sha256(bytes(tampered)).hexdigest()
    (key_dir / "keystore.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(StorageError, match="decrypt"):
        store.load_encrypted()
    # Metadata tamper (key_set_id is authenticated as AAD) is rejected.
    meta["key_set_id"] = "other-id"
    (key_dir / "keystore.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(StorageError, match="decrypt|unexpected"):
        store.load_encrypted()


def test_keystore_kek_sources_passphrase_provider_env_and_file(tmp_path, monkeypatch):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    # Passphrase (scrypt).
    kd = tmp_path / "pass"
    pstore = _synthetic_store(kd, key_passphrase="correct horse battery staple")
    _save_synthetic(pstore)
    meta = json.loads((kd / "keystore.json").read_text(encoding="utf-8"))
    assert meta["kdf"] == "scrypt" and meta["kek_source"] == "passphrase"
    assert meta["kdf_params"]["n"] == 2**14
    assert "correct horse" not in (kd / "keystore.json").read_text(encoding="utf-8")
    unlocked = _synthetic_store(kd, key_passphrase="correct horse battery staple")
    work, _, _ = unlocked.load_encrypted()
    unlocked.cleanup_work_dir(work)
    with pytest.raises(StorageError, match="unlock|decrypt|unwrap"):
        _synthetic_store(kd, key_passphrase="wrong").load_encrypted()

    # KMS-style provider callback and raw base64/hex KEKs.
    raw = os.urandom(32)
    calls = []
    provider = lambda: (calls.append(1), raw)[1]  # noqa: E731
    kd_provider = tmp_path / "provider"
    store = _synthetic_store(kd_provider, kek_provider=provider)
    _save_synthetic(store)
    assert calls
    assert json.loads((kd_provider / "keystore.json").read_text())["kek_source"] == "provider"
    provider_unlock = _synthetic_store(kd_provider, kek_provider=lambda: raw)
    work, _, _ = provider_unlock.load_encrypted()
    assert work.exists()
    provider_unlock.cleanup_work_dir(work)
    hex_store = _synthetic_store(tmp_path / "hex", kek=raw.hex())
    _save_synthetic(hex_store)
    b64_store = _synthetic_store(tmp_path / "b64", kek=base64.b64encode(raw).decode())
    _save_synthetic(b64_store)
    with pytest.raises(StorageError, match="32 bytes"):
        _synthetic_store(tmp_path / "bad", kek=b"short")

    # Environment base64 KEK and 0600 key file.
    monkeypatch.setenv("HESURROGATE_KEY_KEK", base64.b64encode(raw).decode())
    env_store = _synthetic_store(tmp_path / "env")
    _save_synthetic(env_store)
    assert json.loads((tmp_path / "env" / "keystore.json").read_text())["kek_source"] == "env"
    work, _, _ = _synthetic_store(tmp_path / "env").load_encrypted()
    env_store.cleanup_work_dir(work)
    monkeypatch.delenv("HESURROGATE_KEY_KEK")

    kek_file = tmp_path / "kek.bin"
    kek_file.write_bytes(raw)
    os.chmod(kek_file, 0o600)
    monkeypatch.setenv("HESURROGATE_KEY_KEK_FILE", str(kek_file))
    file_store = _synthetic_store(tmp_path / "envfile")
    _save_synthetic(file_store)
    assert json.loads((tmp_path / "envfile" / "keystore.json").read_text())["kek_source"] == (
        "env-file"
    )
    os.chmod(kek_file, 0o644)
    with pytest.raises(StorageError, match="chmod 600"):
        _synthetic_store(tmp_path / "envfile").load_encrypted()


def test_plaintext_meta_and_legacy_migration_encrypt_keys(tmp_path, monkeypatch):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    key_dir = tmp_path / "keys"
    # Explicit plaintext metadata (dev-only) then migration to encrypted.
    plain = _synthetic_store(key_dir, key_storage="plaintext")
    legacy = key_dir / "ks-legacy"
    legacy.mkdir(parents=True, mode=0o700)
    (legacy / "secretKey_0").write_bytes(b"LEGACY-SECRET")
    keygen = {"secret_seed": 5, "encryption_seed": 6, "seed_source": "os-entropy-128bit"}
    plain.save_plaintext_meta("ks-legacy", keygen)
    assert plain.health()["encrypted_at_rest"] is False
    assert plain.health()["legacy_plaintext_keys"] is True
    assert plain.key_set_id == "ks-legacy"
    assert json.loads((key_dir / "keygen.json").read_text())["secret_seed"] == 5

    encrypted = _synthetic_store(key_dir, kek=os.urandom(32))
    assert encrypted.migrate_legacy_to_encrypted() is True
    assert encrypted.exists() and encrypted.key_set_id == "ks-legacy"
    assert not (key_dir / "ks-legacy").exists()
    assert not (key_dir / "keygen.json").exists()
    assert sorted(path.name for path in key_dir.iterdir()) == ["keys.enc", "keystore.json"]
    work, meta, _ = encrypted.load_encrypted()
    try:
        assert (work / "ks-legacy" / "secretKey_0").read_bytes() == b"LEGACY-SECRET"
        assert meta["keygen"]["secret_seed"] == 5
        assert meta["keygen"]["encryption_seed"] == 6
    finally:
        encrypted.cleanup_work_dir(work)

    # Old pre-G3.2 plaintext directory without keygen.json uses concrete's legacy seeds.
    old_dir = tmp_path / "old"
    (old_dir / "old-id").mkdir(parents=True)
    (old_dir / "old-id" / "secretKey_0").write_bytes(b"OLD-SECRET")
    migrated = _synthetic_store(old_dir, kek=os.urandom(32))
    assert migrated.migrate_legacy_to_encrypted() is True
    work, meta, _ = migrated.load_encrypted()
    try:
        assert meta["keygen"] == {
            "secret_seed": 0,
            "encryption_seed": 0,
            "seed_source": "legacy-concrete-default",
        }
    finally:
        migrated.cleanup_work_dir(work)


def test_seed_policy_defaults_to_os_entropy_and_forbids_fixed_seeds_outside_tests(
    monkeypatch,
):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    assert environment_mode() == "development"
    s1, e1, src1 = resolve_keygen_seeds(error_cls=SeedError)
    s2, e2, src2 = resolve_keygen_seeds(error_cls=SeedError)
    assert src1 == src2 == "os-entropy-128bit"
    assert s1 != s2 and e1 != e2
    assert 0 <= s1 < 2**128 and 0 <= e1 < 2**128
    for kwargs in (
        {"secret_seed": 7},
        {"encryption_seed": 8},
        {"secret_seed": 1, "encryption_seed": 2},
    ):
        with pytest.raises(SeedError, match="forbidden outside a test environment"):
            resolve_keygen_seeds(error_cls=SeedError, **kwargs)
    # Production overrides a test runner environment.
    monkeypatch.setenv("HESURROGATE_MODE", "prod")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "still-set")
    assert environment_mode() == "production"
    with pytest.raises(SeedError, match="forbidden outside a test environment"):
        resolve_keygen_seeds(secret_seed=1, encryption_seed=2, error_cls=SeedError)
    monkeypatch.setenv("HESURROGATE_MODE", "test")
    s, e, src = resolve_keygen_seeds(secret_seed=1, encryption_seed=2, error_cls=SeedError)
    assert (s, e, src) == (1, 2, "test-fixed")
    s, e, src = resolve_keygen_seeds(secret_seed=1, error_cls=SeedError)
    assert src == "test-partial" and s == 1 and isinstance(e, int)
    for bad in (True, -1, 2**128, "1", 1.5):
        with pytest.raises(SeedError):
            resolve_keygen_seeds(secret_seed=bad, error_cls=SeedError)


def test_client_production_mode_refuses_plaintext_and_legacy_key_persistence(
    bundle_dir, registry, tmp_path, monkeypatch
):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "prod")
    with pytest.raises(KeyStorageError, match="plaintext.*refused in production"):
        HEModelClient(bundle_dir, key_dir=tmp_path / "p1", key_storage="plaintext")
    client = HEModelClient(bundle_dir, key_dir=tmp_path / "p2")
    health = client.health()
    assert health["key_storage"]["mode"] == "encrypted"
    assert health["key_storage"]["environment"] == "production"
    assert health["key_storage"]["encrypted_at_rest"] is None
    with pytest.raises(KeyStorageError, match="requires a KEK"):
        client.generate_keys()
    assert not (tmp_path / "p2" / "keystore.json").exists()
    assert not (tmp_path / "p2" / "keys.enc").exists()
    with pytest.raises(KeygenSeedError, match="forbidden outside a test environment"):
        client.generate_keys(secret_seed=1, encryption_seed=2)

    # Legacy plaintext keys are refused at construction in production.
    legacy_dir = tmp_path / "legacy"
    (legacy_dir / "legacy-ks").mkdir(parents=True)
    (legacy_dir / "legacy-ks" / "secretKey_0").write_bytes(b"SECRET")
    with pytest.raises(KeyStorageError, match="legacy plaintext key material"):
        HEModelClient(bundle_dir, key_dir=legacy_dir, kek=os.urandom(32))

    # A development-local KEK envelope is refused in production.
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    dev_dir = tmp_path / "devstore"
    _save_synthetic(_synthetic_store(dev_dir))
    assert (dev_dir / ".keystore-kek").is_file()
    monkeypatch.setenv("HESURROGATE_MODE", "prod")
    with pytest.raises(KeyStorageError, match="local KEK|development"):
        HEModelClient(bundle_dir, key_dir=dev_dir)


def test_client_production_refuses_test_seeded_keystore_before_loading_concrete(
    bundle_dir, registry, tmp_path, monkeypatch
):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    key_dir = tmp_path / "seeded"
    kek = os.urandom(32)
    _save_synthetic(
        _synthetic_store(key_dir, kek=kek),
        keygen={"secret_seed": 10, "encryption_seed": 20, "seed_source": "test-fixed"},
    )
    monkeypatch.setenv("HESURROGATE_MODE", "prod")
    client = HEModelClient(bundle_dir, key_dir=key_dir, kek=kek)
    with pytest.raises(KeygenSeedError, match="fixed test keygen seeds"):
        client._cpu_client()
    # No plaintext work directory may remain after the refusal.
    assert not any(key_dir.glob("secretKey_*"))


def test_client_seed_policy_and_key_storage_health_fast(
    bundle_dir, registry, tmp_path, monkeypatch
):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    client = HEModelClient(bundle_dir, key_dir=tmp_path / "keys", kek=os.urandom(32))
    assert client.key_storage == "encrypted"
    health = client.health()
    assert health["key_storage"]["mode"] == "encrypted"
    assert health["key_storage"]["environment"] == "development"
    assert health["key_storage"]["backend"] == "aes-256-gcm-envelope"
    assert health["has_keys"] is False
    assert "secret_seed" not in json.dumps(health)
    with pytest.raises(KeygenSeedError, match="forbidden outside a test environment"):
        client.generate_keys(secret_seed=1)
    assert client.key_set_id is None and not (tmp_path / "keys").exists()
    with pytest.raises(KeygenSeedError):
        client.generate_keys(secret_seed=True)
    with pytest.raises(KeygenSeedError):
        client.generate_keys(secret_seed=2**128)


# --------------------------------------------------------------- Tier 2 (keys)
@pytest.mark.fhe_execute
def test_encrypted_key_storage_roundtrip_reload_and_random_seeds(
    bundle_dir, registry, tmp_path, monkeypatch
):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "dev")
    key_dir = tmp_path / "keys"
    kek = os.urandom(32)
    client = HEModelClient(bundle_dir, key_dir=key_dir, kek=kek)
    client.generate_keys()
    assert client.key_set_id is not None
    assert sorted(path.name for path in key_dir.iterdir()) == ["keys.enc", "keystore.json"]
    meta_text = (key_dir / "keystore.json").read_text(encoding="utf-8")
    assert "secret_seed" not in meta_text
    assert b"secretKey" not in (key_dir / "keys.enc").read_bytes()
    health = client.health()
    assert health["has_keys"] is True
    assert health["key_storage"]["encrypted_at_rest"] is True
    assert health["key_storage"]["kek_source"] == "raw"

    X = registry["X"]
    server = HEModelServer(bundle_dir)
    request = client.prepare_request(X[:2])
    outputs = RemoteResponse(tuple(server.run(request.evaluation_keys, request.payloads)))
    values = client.decrypt(outputs, n_rows=2)
    expected = registry["pipeline"].predict_proba_with(X[:2], fhe="simulate")
    np.testing.assert_allclose(values, expected, atol=1e-6)

    reloaded = HEModelClient(bundle_dir, key_dir=key_dir, kek=kek)
    assert reloaded.key_set_id == client.key_set_id
    request2 = reloaded.prepare_request(X[:1])
    outputs2 = RemoteResponse(tuple(server.run(request2.evaluation_keys, request2.payloads)))
    values2 = reloaded.decrypt(outputs2, n_rows=1)
    np.testing.assert_allclose(values2, expected[:1], atol=1e-6)
    # No plaintext keyset directory or key files remain after load/generate.
    assert not (key_dir / client.key_set_id).exists()
    assert not list(key_dir.rglob("secretKey_*"))
    assert not list(key_dir.rglob("pbsKey_*"))

    # A second independent keygen uses fresh OS-entropy seeds (different key set).
    other_dir = tmp_path / "keys-other"
    other = HEModelClient(bundle_dir, key_dir=other_dir, kek=kek)
    other.generate_keys()
    assert other.key_set_id != client.key_set_id
    work_a, meta_a, _ = client._keystore.load_encrypted()
    work_b, meta_b, _ = other._keystore.load_encrypted()
    try:
        assert meta_a["keygen"]["seed_source"] == "os-entropy-128bit"
        assert meta_b["keygen"]["seed_source"] == "os-entropy-128bit"
        assert meta_a["keygen"]["secret_seed"] != meta_b["keygen"]["secret_seed"]
        assert (work_a / client.key_set_id / "secretKey_0").read_bytes() != (
            work_b / other.key_set_id / "secretKey_0"
        ).read_bytes()
    finally:
        client._keystore.cleanup_work_dir(work_a)
        other._keystore.cleanup_work_dir(work_b)
    other.close()


@pytest.mark.fhe_execute
def test_fixed_keygen_seeds_allowed_only_in_test_environment_and_stored_encrypted(
    bundle_dir, registry, tmp_path, monkeypatch
):
    _clear_keygen_env(monkeypatch)
    monkeypatch.setenv("HESURROGATE_MODE", "test")
    key_dir = tmp_path / "keys"
    kek = os.urandom(32)
    client = HEModelClient(bundle_dir, key_dir=key_dir, kek=kek)
    client.generate_keys(secret_seed=123, encryption_seed=456)
    meta_text = (key_dir / "keystore.json").read_text(encoding="utf-8")
    assert json.loads(meta_text)["kek_source"] == "raw"
    assert "secret_seed" not in meta_text and "encryption_seed" not in meta_text
    work, meta, _ = client._keystore.load_encrypted()
    try:
        assert meta["keygen"] == {
            "secret_seed": 123,
            "encryption_seed": 456,
            "seed_source": "test-fixed",
        }
    finally:
        client._keystore.cleanup_work_dir(work)
    reloaded = HEModelClient(bundle_dir, key_dir=key_dir, kek=kek)
    assert reloaded.key_set_id == client.key_set_id
    assert reloaded.prepare_request(registry["X"][:1]).n_rows == 1
