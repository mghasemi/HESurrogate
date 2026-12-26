"""Client-side encrypted key storage and keygen-seed policy (Phase G3.2).

Concrete ML writes a generated keyset as plaintext files below
``key_dir/<keyset_id>/``. This module wraps that serialization in an
**envelope-encrypted keystore**:

* every key file is packed into one blob encrypted with AES-256-GCM under a random
  per-keystore data-encryption key (DEK);
* the DEK is wrapped with a key-encryption key (KEK) obtained from a caller-supplied
  provider (KMS/keyring), a raw 32-byte key, a scrypt-derived passphrase, or an
  environment variable / file;
* the plaintext keyset and its keygen seeds exist only inside an ephemeral
  ``0700`` temp directory while Concrete loads them into memory, which is then removed;
* the plaintext ``keystore.json`` metadata never contains seeds or key material.

Production mode (``HESURROGATE_MODE=prod`` or ``HESURROGATE_ENV=production``) refuses
plaintext key persistence and legacy plaintext keysets, and requires an external KEK.
Keygen seeds are 128-bit OS entropy by default; caller-provided fixed/deterministic
seeds are accepted only in a test environment.

Side of the FHE boundary: **client** only. Nothing here touches the server or imports
``concrete``/``torch`` (``cryptography`` is imported lazily inside the AES-GCM helpers
so ``import hesurrogate`` and the docs build stay light).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import shutil
import stat
import struct
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = [
    "KEYSTORE_SCHEMA",
    "KeyStore",
    "KeyStorageError",
    "KeygenSeedError",
    "environment_mode",
    "is_production_mode",
    "is_test_environment",
    "resolve_keygen_seeds",
]

KEYSTORE_SCHEMA = "hesurrogate-keystore/1"
_PLAINTEXT_SCHEMA = "hesurrogate-plaintext-keygen/1"
_BLOB_MAGIC = b"HSKEYS1\n"
_SEED_BITS = 128
_SEED_LIMIT = 1 << _SEED_BITS
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_KEK_ENV = "HESURROGATE_KEY_KEK"
_KEK_FILE_ENV = "HESURROGATE_KEY_KEK_FILE"
_DEV_KEK_NAME = ".keystore-kek"
_KEYGEN_META_NAME = "keygen.json"


class KeyStorageError(RuntimeError):
    """Encrypted key storage could not be configured, written, or unlocked."""


class KeygenSeedError(RuntimeError, ValueError):
    """A deterministic/fixed keygen seed was requested outside a test environment."""


def environment_mode() -> str:
    """Return ``production``, ``test`` or ``development`` for the client process."""
    raw = (
        os.environ.get("HESURROGATE_MODE")
        or os.environ.get("HESURROGATE_ENV")
        or ""
    ).strip().lower()
    if raw in {"prod", "production"}:
        return "production"
    if raw in {"test", "testing"}:
        return "test"
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return "test"
    return "development"


def is_production_mode() -> bool:
    """Whether the client SDK is running in production mode."""
    return environment_mode() == "production"


def is_test_environment() -> bool:
    """Whether deterministic/fixed keygen seeds are permitted."""
    # Production wins even if a test runner sets PYTEST_CURRENT_TEST.
    return environment_mode() == "test"


def _validate_seed(value: int | None, name: str, error_cls: type[Exception]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise error_cls(f"{name} must be a 128-bit non-negative integer or None")
    if value < 0 or value >= _SEED_LIMIT:
        raise error_cls(f"{name} must be in [0, 2**128)")
    return value


def resolve_keygen_seeds(
    secret_seed: int | None = None,
    encryption_seed: int | None = None,
    *,
    error_cls: type[Exception] = KeygenSeedError,
) -> tuple[int, int, str]:
    """Validate optional seeds and generate 128-bit OS entropy by default.

    Args:
        secret_seed: Optional fixed private-key seed (tests only).
        encryption_seed: Optional fixed encryption seed (tests only).
        error_cls: Exception type raised for policy/range violations.

    Returns:
        ``(secret_seed, encryption_seed, seed_source)`` where ``seed_source`` is
        ``"os-entropy-128bit"``, ``"test-fixed"`` or ``"test-partial"``. The seed
        values must be stored only inside the encrypted keystore, never logged.

    Raises:
        KeygenSeedError: When a fixed seed is supplied outside a test environment,
            or a supplied seed is not a 128-bit integer.
    """
    secret = _validate_seed(secret_seed, "secret_seed", error_cls)
    encryption = _validate_seed(encryption_seed, "encryption_seed", error_cls)
    if secret is not None or encryption is not None:
        if not is_test_environment():
            raise error_cls(
                "deterministic/fixed keygen seeds are forbidden outside a test "
                "environment; omit secret_seed/encryption_seed to use 128-bit OS entropy"
            )
        source = "test-fixed" if secret is not None and encryption is not None else "test-partial"
        if secret is None:
            secret = secrets.randbits(_SEED_BITS)
        if encryption is None:
            encryption = secrets.randbits(_SEED_BITS)
        return secret, encryption, source
    return (
        secrets.randbits(_SEED_BITS),
        secrets.randbits(_SEED_BITS),
        "os-entropy-128bit",
    )


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: Any, error_cls: type[Exception], what: str) -> bytes:
    try:
        return base64.b64decode(str(text), validate=True)
    except Exception as error:
        raise error_cls(f"{what} is not valid base64") from error


def _atomic_write(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _aes_gcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as error:  # pragma: no cover - cryptography ships with concrete-python
        raise KeyStorageError(
            "encrypted key storage requires the 'cryptography' package "
            "(AES-GCM); install hesurrogate with its core dependencies"
        ) from error
    return AESGCM


def _derive_scrypt(passphrase: str, salt: bytes, *, n: int, r: int, p: int) -> bytes:
    try:
        from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    except ImportError as error:  # pragma: no cover
        raise KeyStorageError(
            "passphrase key storage requires the 'cryptography' package"
        ) from error
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase.encode("utf-8"))


def _decode_kek_value(value: str, error_cls: type[Exception]) -> bytes:
    text = value.strip()
    if not text:
        raise error_cls("empty KEK value")
    if len(text) == 64:
        try:
            raw = bytes.fromhex(text)
            if len(raw) == 32:
                return raw
        except ValueError:
            pass
    try:
        raw = base64.b64decode(text, validate=True)
    except Exception:
        raw = b""
    if len(raw) != 32:
        raise error_cls("KEK must be a 32-byte key encoded as base64 or 64 hex characters")
    return raw


def _as_kek_bytes(value: Any, error_cls: type[Exception], source: str) -> bytes:
    if isinstance(value, bytearray):
        value = bytes(value)
    if isinstance(value, str):
        return _decode_kek_value(value, error_cls)
    if isinstance(value, (bytes, memoryview)):
        raw = bytes(value)
        if len(raw) != 32:
            raise error_cls(f"{source} must provide exactly 32 bytes")
        return raw
    raise error_cls(f"{source} must provide 32 bytes (bytes or base64/hex string)")


def _read_kek_file(path: str | Path, error_cls: type[Exception]) -> bytes:
    target = Path(path)
    if not target.is_file():
        raise error_cls(f"KEK file {target} does not exist")
    mode = stat.S_IMODE(target.stat().st_mode)
    if mode & 0o077:
        raise error_cls(
            f"KEK file {target} has mode {oct(mode)}; chmod 600 (or 400) so group/others "
            "cannot read the key-encryption key"
        )
    raw = target.read_bytes()
    if len(raw) == 32:
        return raw
    text = raw.decode("utf-8", errors="strict").strip()
    return _decode_kek_value(text, error_cls)


def _safe_member_path(rel: str, error_cls: type[Exception]) -> PurePosixPath:
    if not isinstance(rel, str) or not rel or "\\" in rel:
        raise error_cls(f"unsafe key-file path {rel!r}")
    path = PurePosixPath(rel)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise error_cls(f"unsafe key-file path {rel!r}")
    return path


def _pack_blob(files: dict[str, bytes], keygen: dict[str, Any]) -> bytes:
    entries = []
    offset_data: list[bytes] = []
    for rel in sorted(files):
        data = files[rel]
        entries.append(
            {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
        offset_data.append(data)
    header = {
        "format": "hesurrogate-keyset/1",
        "files": entries,
        "keygen": {
            "secret_seed": int(keygen["secret_seed"]),
            "encryption_seed": int(keygen["encryption_seed"]),
            "seed_source": str(keygen.get("seed_source") or "os-entropy-128bit"),
        },
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _BLOB_MAGIC + struct.pack(">I", len(header_bytes)) + header_bytes + b"".join(offset_data)


def _unpack_blob(
    data: bytes, error_cls: type[Exception]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    if not data.startswith(_BLOB_MAGIC):
        raise error_cls("keystore blob has an unrecognised header")
    cursor = len(_BLOB_MAGIC)
    if len(data) < cursor + 4:
        raise error_cls("keystore blob is truncated")
    (header_len,) = struct.unpack(">I", data[cursor : cursor + 4])
    cursor += 4
    if header_len > 16 * 1024 * 1024 or len(data) < cursor + header_len:
        raise error_cls("keystore blob header is truncated or invalid")
    try:
        header = json.loads(data[cursor : cursor + header_len].decode("utf-8"))
    except Exception as error:
        raise error_cls("keystore blob header is not valid JSON") from error
    cursor += header_len
    if not isinstance(header, dict) or header.get("format") != "hesurrogate-keyset/1":
        raise error_cls("keystore blob header has an unexpected format")
    entries = header.get("files")
    keygen_raw = header.get("keygen")
    if not isinstance(entries, list) or not isinstance(keygen_raw, dict):
        raise error_cls("keystore blob header is missing files/keygen")
    files: dict[str, bytes] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise error_cls("keystore blob file entry is malformed")
        rel = _safe_member_path(entry.get("path"), error_cls)
        size = entry.get("bytes")
        digest = entry.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise error_cls(f"keystore blob entry {rel} has an invalid size")
        if cursor + size > len(data):
            raise error_cls(f"keystore blob is truncated inside {rel}")
        payload = data[cursor : cursor + size]
        cursor += size
        if hashlib.sha256(payload).hexdigest() != digest:
            raise error_cls(f"keystore blob checksum mismatch for {rel}")
        files[str(rel)] = payload
    if cursor != len(data):
        raise error_cls("keystore blob has trailing bytes")
    secret_seed = _validate_seed(
        keygen_raw.get("secret_seed"), "secret_seed", error_cls
    )
    encryption_seed = _validate_seed(
        keygen_raw.get("encryption_seed"), "encryption_seed", error_cls
    )
    if secret_seed is None or encryption_seed is None:
        raise error_cls("keystore blob is missing keygen seeds")
    keygen = {
        "secret_seed": secret_seed,
        "encryption_seed": encryption_seed,
        "seed_source": str(keygen_raw.get("seed_source") or "os-entropy-128bit"),
    }
    return files, keygen


def _collect_work_dir(
    work_dir: Path, error_cls: type[Exception]
) -> tuple[str, dict[str, bytes]]:
    dirs = sorted(
        path for path in work_dir.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    if len(dirs) != 1:
        raise error_cls(
            f"expected exactly one concrete keyset directory in {work_dir}, got {len(dirs)}"
        )
    key_dir = dirs[0]
    files: dict[str, bytes] = {}
    for path in sorted(key_dir.rglob("*")):
        if path.is_symlink():
            raise error_cls(f"refusing symlink in keyset directory: {path.name}")
        if path.is_file():
            rel = path.relative_to(key_dir).as_posix()
            files[rel] = path.read_bytes()
    if not files:
        raise error_cls("concrete generated no key files")
    return key_dir.name, files


def _write_work_dir(
    work_dir: Path, key_set_id: str, files: dict[str, bytes], error_cls: type[Exception]
) -> None:
    for rel, payload in sorted(files.items()):
        member = _safe_member_path(rel, error_cls)
        target = work_dir / key_set_id / Path(*member.parts)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.chmod(target, 0o600)


class KeyStore:
    """Envelope-encrypted (or explicitly plaintext) local key directory manager.

    Args:
        key_dir: Client key directory (outside the bundle).
        task_name: Bundle task name recorded in metadata.
        model_version: Bundle model version recorded in metadata.
        key_storage: ``"encrypted"`` (default) or ``"plaintext"`` (development only).
        kek_provider: Optional callable returning a 32-byte KEK (KMS/keyring adapter).
        kek: Optional raw 32-byte KEK (or base64/hex string).
        key_passphrase: Optional passphrase; a scrypt-derived KEK encrypts the DEK.
        error_cls: Exception class raised for storage/policy errors.
        seed_error_cls: Exception class raised for seed-policy errors.
    """

    def __init__(
        self,
        key_dir: str | Path,
        *,
        task_name: str,
        model_version: str,
        key_storage: str = "encrypted",
        kek_provider: Callable[[], bytes] | None = None,
        kek: bytes | str | None = None,
        key_passphrase: str | None = None,
        error_cls: type[Exception] = KeyStorageError,
        seed_error_cls: type[Exception] = KeygenSeedError,
    ) -> None:
        if key_storage not in {"encrypted", "plaintext"}:
            raise error_cls(
                f"key_storage must be 'encrypted' or 'plaintext'; got {key_storage!r}"
            )
        self.key_dir = Path(key_dir)
        self.task_name = str(task_name)
        self.model_version = str(model_version)
        self.key_storage = key_storage
        self.environment = environment_mode()
        self.is_production = self.environment == "production"
        self.error_cls = error_cls
        self.seed_error_cls = seed_error_cls
        if kek_provider is not None and not callable(kek_provider):
            raise error_cls("kek_provider must be callable or None")
        if key_passphrase is not None and not isinstance(key_passphrase, str):
            raise error_cls("key_passphrase must be a string or None")
        self.kek_provider = kek_provider
        self.key_passphrase = key_passphrase
        self.kek: bytes | None = None
        if kek is not None:
            self.kek = _as_kek_bytes(kek, error_cls, "kek")
        self._work_dirs: set[Path] = set()
        self._last_kek_source: str | None = None
        if self.is_production:
            if self.key_storage == "plaintext":
                raise error_cls(
                    "unencrypted private key storage (key_storage='plaintext') is refused "
                    "in production mode; use the default envelope-encrypted keystore"
                )
            if self.legacy_key_set_ids() or self.plaintext_meta_path().is_file():
                raise error_cls(
                    "refusing legacy plaintext key material in production mode; "
                    "migrate it in development mode or delete and regenerate keys"
                )
            meta = self.read_metadata()
            if meta is not None and meta.get("kek_source") == "local-dev-file":
                raise error_cls(
                    "refusing a development-local KEK keystore in production mode; "
                    "re-encrypt with an external KEK provider/env key"
                )

    # ------------------------------------------------------------------ paths
    @property
    def keystore_path(self) -> Path:
        return self.key_dir / "keystore.json"

    @property
    def blob_path(self) -> Path:
        return self.key_dir / "keys.enc"

    @property
    def dev_kek_path(self) -> Path:
        return self.key_dir / _DEV_KEK_NAME

    def plaintext_meta_path(self) -> Path:
        return self.key_dir / _KEYGEN_META_NAME

    # ---------------------------------------------------------------- metadata
    def exists(self) -> bool:
        """Whether an encrypted keystore envelope exists."""
        return self.keystore_path.is_file()

    def read_metadata(self) -> dict[str, Any] | None:
        """Read and validate the plaintext keystore metadata (no secrets inside)."""
        if not self.exists():
            return None
        try:
            meta = json.loads(self.keystore_path.read_text(encoding="utf-8"))
        except Exception as error:
            raise self.error_cls("keystore metadata is not valid JSON") from error
        if not isinstance(meta, dict) or meta.get("schema") != KEYSTORE_SCHEMA:
            raise self.error_cls("keystore metadata has an unexpected schema")
        if not isinstance(meta.get("key_set_id"), str) or not meta["key_set_id"]:
            raise self.error_cls("keystore metadata is missing key_set_id")
        return meta

    def legacy_key_set_ids(self) -> list[str]:
        """Plaintext concrete keyset directory names currently present."""
        if not self.key_dir.is_dir():
            return []
        return sorted(
            path.name
            for path in self.key_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )

    def read_plaintext_meta(self) -> dict[str, Any] | None:
        path = self.plaintext_meta_path()
        if not path.is_file():
            return None
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            raise self.error_cls("plaintext keygen metadata is not valid JSON") from error
        if not isinstance(meta, dict) or meta.get("schema") != _PLAINTEXT_SCHEMA:
            raise self.error_cls("plaintext keygen metadata has an unexpected schema")
        return meta

    @property
    def key_set_id(self) -> str | None:
        """Current keyset id from the envelope, plaintext metadata, or legacy dirs."""
        meta = self.read_metadata()
        if meta is not None:
            return str(meta["key_set_id"])
        plain = self.read_plaintext_meta()
        if plain is not None and isinstance(plain.get("key_set_id"), str):
            return plain["key_set_id"]
        legacy = self.legacy_key_set_ids()
        return legacy[0] if legacy else None

    def health(self) -> dict[str, Any]:
        """Secret-free summary of the key-storage state for ``client.health()``."""
        try:
            meta = self.read_metadata()
        except Exception:
            meta = None
        legacy = self.legacy_key_set_ids()
        plain_exists = self.plaintext_meta_path().is_file()
        key_set_id = None
        if meta is not None:
            key_set_id = str(meta["key_set_id"])
        elif plain_exists:
            try:
                plain = self.read_plaintext_meta() or {}
                key_set_id = plain.get("key_set_id")
            except Exception:
                key_set_id = None
        elif legacy:
            key_set_id = legacy[0]
        if meta is not None and not legacy:
            encrypted_at_rest: bool | None = True
        elif legacy or plain_exists:
            encrypted_at_rest = False
        else:
            encrypted_at_rest = None
        return {
            "mode": self.key_storage,
            "environment": self.environment,
            "backend": (
                "aes-256-gcm-envelope"
                if self.key_storage == "encrypted"
                else "concrete-plaintext-files"
            ),
            "encrypted_at_rest": encrypted_at_rest,
            "keystore_present": meta is not None,
            "legacy_plaintext_keys": bool(legacy or plain_exists),
            "kek_source": None if meta is None else meta.get("kek_source"),
            "key_set_id": key_set_id,
            "cipher": None if meta is None else meta.get("cipher"),
        }

    # ------------------------------------------------------------------ KEK
    def _validate_kek(self, value: Any, source: str) -> bytes:
        return _as_kek_bytes(value, self.error_cls, source)

    def _env_kek(self) -> tuple[bytes, str] | None:
        raw = os.environ.get(_KEK_ENV)
        if raw:
            return _decode_kek_value(raw, self.error_cls), "env"
        path = os.environ.get(_KEK_FILE_ENV)
        if path:
            return _read_kek_file(path, self.error_cls), "env-file"
        return None

    def _dev_kek(self, *, create: bool) -> bytes:
        if self.is_production:
            raise self.error_cls(
                "a local development KEK is not accepted in production mode; provide "
                "kek_provider=, kek=, key_passphrase=, HESURROGATE_KEY_KEK or "
                "HESURROGATE_KEY_KEK_FILE"
            )
        path = self.dev_kek_path
        if path.is_file():
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode & 0o077:
                raise self.error_cls(
                    f"development KEK file {path} has mode {oct(mode)}; chmod 600"
                )
            raw = path.read_bytes()
            if len(raw) != 32:
                raise self.error_cls("development KEK file is corrupt (expected 32 bytes)")
            return raw
        if not create:
            raise self.error_cls("development KEK file is missing")
        self.key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.key_dir, 0o700)
        raw = os.urandom(32)
        _atomic_write(path, raw, mode=0o600)
        return raw

    def assert_can_write_encrypted(self) -> None:
        """Fail fast before spending keygen time when no KEK can encrypt the store."""
        if self.kek_provider is not None:
            self._validate_kek(self.kek_provider(), "kek_provider()")
            return
        if self.kek is not None:
            return
        if self.key_passphrase is not None:
            return
        env = self._env_kek()
        if env is not None:
            return
        if not self.is_production:
            return
        raise self.error_cls(
            "encrypted key storage in production mode requires a KEK via "
            "kek_provider=, kek=, key_passphrase=, HESURROGATE_KEY_KEK or "
            "HESURROGATE_KEY_KEK_FILE"
        )

    def _resolve_kek_for_write(self) -> tuple[bytes, dict[str, Any]]:
        """Resolve KEK + KDF metadata for a new envelope (never returns seeds)."""
        if self.kek_provider is not None:
            kek = self._validate_kek(self.kek_provider(), "kek_provider()")
            self._last_kek_source = "provider"
            return kek, {"kdf": "raw", "kdf_params": None, "kek_source": "provider"}
        if self.kek is not None:
            self._last_kek_source = "raw"
            return self.kek, {"kdf": "raw", "kdf_params": None, "kek_source": "raw"}
        if self.key_passphrase is not None:
            salt = os.urandom(16)
            params = {"salt": _b64e(salt), "n": _SCRYPT_N, "r": _SCRYPT_R, "p": _SCRYPT_P}
            kek = _derive_scrypt(
                self.key_passphrase,
                salt,
                n=_SCRYPT_N,
                r=_SCRYPT_R,
                p=_SCRYPT_P,
            )
            self._last_kek_source = "passphrase"
            return kek, {"kdf": "scrypt", "kdf_params": params, "kek_source": "passphrase"}
        env = self._env_kek()
        if env is not None:
            kek, source = env
            self._last_kek_source = source
            return kek, {"kdf": "raw", "kdf_params": None, "kek_source": source}
        if self.is_production:
            raise self.error_cls(
                "encrypted key storage in production mode requires a KEK via "
                "kek_provider=, kek=, key_passphrase=, HESURROGATE_KEY_KEK or "
                "HESURROGATE_KEY_KEK_FILE"
            )
        kek = self._dev_kek(create=True)
        self._last_kek_source = "local-dev-file"
        return kek, {"kdf": "raw", "kdf_params": None, "kek_source": "local-dev-file"}

    def _resolve_kek_from_metadata(self, meta: dict[str, Any]) -> bytes:
        kdf = meta.get("kdf")
        if kdf == "scrypt":
            if self.key_passphrase is None:
                raise self.error_cls(
                    "this keystore is passphrase-encrypted; pass key_passphrase= to unlock it"
                )
            params = meta.get("kdf_params") or {}
            salt = _b64d(params.get("salt"), self.error_cls, "kdf salt")
            try:
                n = int(params.get("n", _SCRYPT_N))
                r = int(params.get("r", _SCRYPT_R))
                p = int(params.get("p", _SCRYPT_P))
            except (TypeError, ValueError) as error:
                raise self.error_cls("keystore scrypt parameters are invalid") from error
            return _derive_scrypt(self.key_passphrase, salt, n=n, r=r, p=p)
        if kdf != "raw":
            raise self.error_cls(f"unsupported keystore KDF {kdf!r}")
        if self.kek_provider is not None:
            return self._validate_kek(self.kek_provider(), "kek_provider()")
        if self.kek is not None:
            return self.kek
        env = self._env_kek()
        if env is not None:
            return env[0]
        if meta.get("kek_source") == "local-dev-file":
            return self._dev_kek(create=False)
        raise self.error_cls(
            "this raw-KEK keystore needs the matching KEK via kek_provider=, kek=, "
            "HESURROGATE_KEY_KEK or HESURROGATE_KEY_KEK_FILE"
        )

    # -------------------------------------------------------------- work dirs
    def new_work_dir(self) -> Path:
        """Create an ephemeral 0700 temp directory for Concrete's plaintext keyset."""
        path = Path(tempfile.mkdtemp(prefix="hesurrogate-keyset-"))
        os.chmod(path, 0o700)
        self._work_dirs.add(path)
        return path

    def cleanup_work_dir(self, path: Path) -> None:
        """Remove a temp work directory (plaintext keys must not linger)."""
        shutil.rmtree(path, ignore_errors=True)
        self._work_dirs.discard(path)

    def cleanup_all(self) -> None:
        for path in list(self._work_dirs):
            self.cleanup_work_dir(path)

    # ------------------------------------------------------------ encrypted I/O
    def save_encrypted_from_work(
        self,
        work_dir: Path,
        *,
        keygen: dict[str, Any],
        evaluation_key_sha256: str | None = None,
    ) -> str:
        """Encrypt the concrete keyset files in ``work_dir`` into the envelope."""
        key_set_id, files = _collect_work_dir(work_dir, self.error_cls)
        kek, kdf_meta = self._resolve_kek_for_write()
        dek = os.urandom(32)
        aes = _aes_gcm()
        wrap_nonce = os.urandom(12)
        aad_wrap = b"hesurrogate-keystore/1:kek"
        wrapped_dek = aes(kek).encrypt(wrap_nonce, dek, aad_wrap)
        data_nonce = os.urandom(12)
        aad_data = f"hesurrogate-keystore/1:data:{key_set_id}".encode()
        blob = _pack_blob(files, keygen)
        ciphertext = aes(dek).encrypt(data_nonce, blob, aad_data)
        entries = [
            {
                "path": rel,
                "bytes": len(files[rel]),
                "sha256": hashlib.sha256(files[rel]).hexdigest(),
            }
            for rel in sorted(files)
        ]
        metadata = {
            "schema": KEYSTORE_SCHEMA,
            "cipher": "AES-256-GCM",
            **kdf_meta,
            "key_set_id": key_set_id,
            "wrap_nonce": _b64e(wrap_nonce),
            "wrapped_dek": _b64e(wrapped_dek),
            "data_nonce": _b64e(data_nonce),
            "blob_file": self.blob_path.name,
            "blob_bytes": len(ciphertext),
            "blob_sha256": hashlib.sha256(ciphertext).hexdigest(),
            "evaluation_key_sha256": evaluation_key_sha256,
            "files": entries,
            "task_name": self.task_name,
            "model_version": self.model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.key_dir, 0o700)
        _atomic_write(self.blob_path, ciphertext, mode=0o600)
        _atomic_write(
            self.keystore_path,
            (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            mode=0o600,
        )
        return key_set_id

    def load_encrypted(self) -> tuple[Path, dict[str, Any], str | None]:
        """Decrypt the envelope into a fresh ephemeral work directory.

        Returns:
            ``(work_dir, metadata, evaluation_key_sha256)`` — the caller must call
            :meth:`cleanup_work_dir` as soon as Concrete has loaded the keyset into
            memory. The plaintext key material is stored only in that ``0700`` dir.
        """
        meta = self.read_metadata()
        if meta is None:
            raise self.error_cls("no encrypted keystore present")
        if meta.get("cipher") != "AES-256-GCM":
            raise self.error_cls(f"unsupported keystore cipher {meta.get('cipher')!r}")
        blob_path = self.key_dir / str(meta.get("blob_file") or self.blob_path.name)
        if not blob_path.is_file():
            raise self.error_cls(f"keystore blob is missing: {blob_path.name}")
        blob_bytes = blob_path.read_bytes()
        if hashlib.sha256(blob_bytes).hexdigest() != meta.get("blob_sha256"):
            raise self.error_cls("keystore blob checksum mismatch (file tampered)")
        kek = self._resolve_kek_from_metadata(meta)
        aes = _aes_gcm()
        try:
            wrapped_dek = _b64d(meta.get("wrapped_dek"), self.error_cls, "wrapped DEK")
            wrap_nonce = _b64d(meta.get("wrap_nonce"), self.error_cls, "wrap nonce")
            dek = aes(kek).decrypt(wrap_nonce, wrapped_dek, b"hesurrogate-keystore/1:kek")
        except KeyStorageError:
            raise
        except Exception as error:
            raise self.error_cls(
                "could not unwrap the keystore DEK: wrong KEK or tampered metadata"
            ) from error
        key_set_id = str(meta["key_set_id"])
        try:
            data_nonce = _b64d(meta.get("data_nonce"), self.error_cls, "data nonce")
            aad_data = f"hesurrogate-keystore/1:data:{key_set_id}".encode()
            plaintext_blob = aes(dek).decrypt(data_nonce, blob_bytes, aad_data)
        except KeyStorageError:
            raise
        except Exception as error:
            raise self.error_cls(
                "could not decrypt the keystore blob: wrong KEK or tampered ciphertext"
            ) from error
        files, keygen = _unpack_blob(plaintext_blob, self.error_cls)
        meta_files = meta.get("files")
        if not isinstance(meta_files, list) or len(meta_files) != len(files):
            raise self.error_cls("keystore metadata file list does not match the blob")
        for entry in meta_files:
            if not isinstance(entry, dict) or entry.get("path") not in files:
                raise self.error_cls("keystore metadata file list does not match the blob")
            payload = files[str(entry["path"])]
            if entry.get("bytes") != len(payload) or entry.get("sha256") != hashlib.sha256(
                payload
            ).hexdigest():
                raise self.error_cls("keystore metadata file digest does not match the blob")
        work = self.new_work_dir()
        try:
            _write_work_dir(work, key_set_id, files, self.error_cls)
        except Exception:
            self.cleanup_work_dir(work)
            raise
        meta = dict(meta)
        meta["keygen"] = keygen
        return work, meta, meta.get("evaluation_key_sha256")

    # -------------------------------------------------------- plaintext/migration
    def save_plaintext_meta(self, key_set_id: str, keygen: dict[str, Any]) -> None:
        """Write the seed metadata for explicit development plaintext key storage."""
        if self.is_production:
            raise self.error_cls("plaintext key metadata is refused in production mode")
        payload = {
            "schema": _PLAINTEXT_SCHEMA,
            "key_set_id": key_set_id,
            "secret_seed": int(keygen["secret_seed"]),
            "encryption_seed": int(keygen["encryption_seed"]),
            "seed_source": str(keygen.get("seed_source") or "os-entropy-128bit"),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.key_dir, 0o700)
        _atomic_write(
            self.plaintext_meta_path(),
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            mode=0o600,
        )

    def plaintext_keygen_info(self) -> dict[str, Any]:
        """Return seeds for explicit dev plaintext storage (never in production)."""
        if self.is_production:
            raise self.error_cls("plaintext key material is refused in production mode")
        meta = self.read_plaintext_meta()
        if meta is None:
            raise self.error_cls("no plaintext keygen metadata present")
        secret = _validate_seed(meta.get("secret_seed"), "secret_seed", self.error_cls)
        encryption = _validate_seed(
            meta.get("encryption_seed"), "encryption_seed", self.error_cls
        )
        if secret is None or encryption is None:
            raise self.error_cls("plaintext keygen metadata is missing seeds")
        return {
            "secret_seed": secret,
            "encryption_seed": encryption,
            "seed_source": str(meta.get("seed_source") or "os-entropy-128bit"),
        }

    def migrate_legacy_to_encrypted(self) -> bool:
        """Encrypt an existing legacy plaintext keyset in development mode.

        Returns ``True`` when a legacy keyset was migrated and removed.
        """
        if self.key_storage != "encrypted" or self.exists():
            return False
        legacy = self.legacy_key_set_ids()
        if len(legacy) > 1:
            raise self.error_cls(
                "multiple plaintext key sets are present in key_dir; clean up stale "
                "keysets before enabling encrypted key storage"
            )
        plain_meta = self.read_plaintext_meta()
        if not legacy and plain_meta is None:
            return False
        key_set_id = legacy[0] if legacy else str(plain_meta["key_set_id"])
        if legacy:
            source_dir = self.key_dir / legacy[0]
            files: dict[str, bytes] = {}
            for path in sorted(source_dir.rglob("*")):
                if path.is_symlink():
                    raise self.error_cls(f"refusing symlink in legacy keyset: {path.name}")
                if path.is_file():
                    rel = path.relative_to(source_dir).as_posix()
                    files[rel] = path.read_bytes()
            if not files:
                raise self.error_cls("legacy plaintext keyset directory is empty")
        else:
            # Metadata existed without a directory: let decryption/verification fail clearly.
            files = {}
            raise self.error_cls("plaintext keygen metadata exists but the keyset is missing")
        if plain_meta is not None:
            seed_source = str(plain_meta.get("seed_source") or "os-entropy-128bit")
            secret = _validate_seed(
                plain_meta.get("secret_seed"), "secret_seed", self.error_cls
            )
            encryption = _validate_seed(
                plain_meta.get("encryption_seed"), "encryption_seed", self.error_cls
            )
            if secret is None or encryption is None:
                raise self.error_cls("plaintext keygen metadata is missing seeds")
        else:
            # Pre-G3.2 key sets were generated by concrete's default seed path.
            secret, encryption, seed_source = 0, 0, "legacy-concrete-default"
        keygen = {
            "secret_seed": secret,
            "encryption_seed": encryption,
            "seed_source": seed_source,
        }
        work = self.new_work_dir()
        try:
            target = work / key_set_id
            target.mkdir(parents=True, mode=0o700)
            for rel, payload in sorted(files.items()):
                self._write_file(target / rel, payload)
            self.save_encrypted_from_work(work, keygen=keygen, evaluation_key_sha256=None)
        finally:
            self.cleanup_work_dir(work)
        if legacy:
            shutil.rmtree(self.key_dir / legacy[0])
        try:
            self.plaintext_meta_path().unlink()
        except OSError:
            pass
        return True

    def _write_file(self, path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.chmod(path, 0o600)

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.cleanup_all()
        except Exception:
            pass
