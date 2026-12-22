"""Evaluation-key store: public keys only, bound to one user, task and version.

Concrete ML's serving flow is: the client generates a keypair, keeps the **secret** key, and
uploads the **public evaluation key**; the server then evaluates with that public key and can
never decrypt. This module stores exactly that public half, which is why nothing here has a
route that accepts a secret key, and why the audit log records sizes and digests rather than
bytes.

Each stored key is a pair of files under ``keys/<user_id>/<task>/<version>/``::

    <key_uid>.ek    the serialized evaluation key (opaque bytes)
    <key_uid>.json  the binding: (user, task, resolved version, arch, bytes, timestamps)

Binding is the security property. A key generated for version A is useless against version
B's circuit (different cryptographic parameters), so the store refuses to hand one out for a
different version — that refusal is what makes ``/predict-fhe`` honest.

Caps exist because evaluation keys are large (tens to hundreds of megabytes each): a per-key
size limit, a per-(user, task, version) count limit, and a TTL swept on every touch.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings
from .safety import safe_segment

__all__ = ["EvaluationKeyStore", "KeyError_", "KeyRecord", "key_store"]


class KeyError_(ValueError):
    """A refused or unknown evaluation key (named to avoid shadowing the builtin)."""


@dataclass(frozen=True)
class KeyRecord:
    """Metadata of one stored evaluation key (never the key bytes)."""

    key_uid: str
    user_id: int | str
    task_name: str
    model_version: str
    arch: str | None
    bytes: int
    sha256: str
    created_at: str
    expires_at: str | None
    #: Circuit ciphertext format the key is bound to (``concrete``/``tfhe-rs``), when known.
    ciphertext_format: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_uid": self.key_uid,
            "user_id": self.user_id,
            "task_name": self.task_name,
            "model_version": self.model_version,
            "arch": self.arch,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "ciphertext_format": self.ciphertext_format,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class EvaluationKeyStore:
    """Filesystem store of public evaluation keys, with caps and a TTL sweep."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or settings.keys_dir)

    # ------------------------------------------------------------------ internals
    def _dir(self, user_id: int | str, task_name: str, model_version: str) -> Path:
        return (
            self.root
            / safe_segment(str(user_id), "user id")
            / safe_segment(task_name, "task name")
            / safe_segment(model_version, "model version")
        )

    def _metadata_paths(self, user_id: int | str, task_name: str, model_version: str):
        directory = self._dir(user_id, task_name, model_version)
        return directory.glob("*.json")

    def _read(self, path: Path) -> KeyRecord | None:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        try:
            return KeyRecord(**document)
        except TypeError:
            return None

    def _expired(self, record: KeyRecord) -> bool:
        if not record.expires_at:
            return False
        try:
            expiry = datetime.fromisoformat(record.expires_at)
        except ValueError:
            return True
        return datetime.now(timezone.utc) >= expiry

    def sweep(self) -> list[str]:
        """Delete every expired key and return the removed ``key_uid`` values."""
        removed = []
        if not self.root.is_dir():
            return removed
        for metadata in self.root.rglob("*.json"):
            record = self._read(metadata)
            if record is not None and self._expired(record):
                self._delete_files(metadata.parent, record.key_uid)
                removed.append(record.key_uid)
        return removed

    def _delete_files(self, directory: Path, key_uid: str) -> None:
        for suffix in (".ek", ".json"):
            try:
                (directory / f"{key_uid}{suffix}").unlink()
            except FileNotFoundError:
                continue
            except OSError:
                continue

    # ----------------------------------------------------------------------- write
    def put(
        self,
        user_id: int | str,
        task_name: str,
        model_version: str,
        payload: bytes,
        *,
        arch: str | None = None,
        ciphertext_format: str | None = None,
    ) -> KeyRecord:
        """Store one public evaluation key and return its binding record.

        Raises:
            KeyError_: When the key is empty, above the size cap, or the caller already
                holds the maximum number of keys for this (task, version).
        """
        if not payload:
            raise KeyError_("the uploaded evaluation key is empty")
        limit = int(settings.max_evaluation_key_mb) * 1024 * 1024
        if len(payload) > limit:
            raise KeyError_(
                f"the evaluation key is {len(payload)} bytes; the limit is {limit} "
                "(HESURROGATE_MAX_EVAL_KEY_MB)"
            )
        self.sweep()
        existing = [
            record
            for record in (
                self._read(path) for path in self._metadata_paths(user_id, task_name, model_version)
            )
            if record is not None
        ]
        limit_count = int(settings.max_keys_per_task)
        if limit_count and len(existing) >= limit_count:
            raise KeyError_(
                f"user {user_id!r} already holds {len(existing)} keys for "
                f"{task_name}/{model_version}; revoke one before uploading another "
                "(HESURROGATE_MAX_KEYS_PER_TASK)"
            )

        key_uid = uuid.uuid4().hex
        directory = self._dir(user_id, task_name, model_version)
        directory.mkdir(parents=True, exist_ok=True)
        ttl_hours = int(settings.key_ttl_hours or 0)
        expires_at = None
        if ttl_hours > 0:
            expiry = time.time() + ttl_hours * 3600
            expires_at = datetime.fromtimestamp(expiry, timezone.utc).isoformat(timespec="seconds")
        record = KeyRecord(
            key_uid=key_uid,
            user_id=user_id,
            task_name=task_name,
            model_version=model_version,
            arch=arch,
            bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            created_at=_now(),
            expires_at=expires_at,
            ciphertext_format=ciphertext_format,
        )
        key_path = directory / f"{key_uid}.ek"
        temporary = key_path.with_suffix(".ek.tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, key_path)
        metadata_path = directory / f"{key_uid}.json"
        metadata_path.write_text(
            json.dumps(record.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return record

    # ------------------------------------------------------------------------ read
    def get(self, key_uid: str) -> tuple[KeyRecord, bytes]:
        """Return ``(record, key bytes)`` or raise :class:`KeyError_`."""
        uid = safe_segment(key_uid, "key uid")
        if self.root.is_dir():
            for metadata in self.root.rglob(f"{uid}.json"):
                record = self._read(metadata)
                if record is None:
                    continue
                if self._expired(record):
                    self._delete_files(metadata.parent, record.key_uid)
                    raise KeyError_(f"evaluation key {key_uid!r} has expired")
                key_path = metadata.parent / f"{record.key_uid}.ek"
                try:
                    return record, key_path.read_bytes()
                except OSError as error:
                    raise KeyError_(f"evaluation key {key_uid!r} is unreadable: {error}") from error
        raise KeyError_(f"no evaluation key {key_uid!r}")

    def find(self, key_uid: str) -> KeyRecord | None:
        """The binding record of one key, or ``None`` (no bytes, no exception)."""
        try:
            return self.get(key_uid)[0]
        except KeyError_:
            return None

    def list(self, user_id: int | str) -> list[dict[str, Any]]:
        """Every active key the user owns, newest first."""
        self.sweep()
        directory = self.root / safe_segment(str(user_id), "user id")
        if not directory.is_dir():
            return []
        records = [
            record.to_dict()
            for record in (self._read(path) for path in directory.rglob("*.json"))
            if record is not None and not self._expired(record)
        ]
        return sorted(records, key=lambda item: item.get("created_at") or "", reverse=True)

    def delete(self, key_uid: str, *, user_id: int | str | None = None) -> KeyRecord:
        """Revoke one key (ownership enforced when ``user_id`` is given)."""
        record, _ = self.get(key_uid)
        if user_id is not None and str(record.user_id) != str(user_id):
            raise KeyError_(f"evaluation key {key_uid!r} does not belong to this user")
        directory = self._dir(record.user_id, record.task_name, record.model_version)
        self._delete_files(directory, record.key_uid)
        return record


#: Process-wide store (the API is one process; a worker-per-process deployment shares files).
key_store = EvaluationKeyStore()
