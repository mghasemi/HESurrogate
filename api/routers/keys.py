"""Evaluation-key management plane (plan §6.2).

A client generates a keypair, keeps the secret key, and uploads the **public evaluation key**
here. The server evaluates with that public key and cannot decrypt — which is the whole point
of the split, so this router accepts no secret key, logs no key bytes, and binds every key to
one user, one task and one resolved model version.

The binding is enforced at inference time, not just recorded: a key generated for version A
cannot evaluate version B's circuit (different cryptographic parameters), so
``/api/inference/.../predict-fhe`` refuses a mismatched pair with 409 rather than producing
garbage that looks like a prediction.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from hesurrogate.bundle.he_bundle import manifest_path
from hesurrogate.bundle.registry import HEModelRegistry

from .. import audit
from ..config import settings
from ..deps import not_found, require_user, unprocessable
from ..keystore import KeyError_, key_store
from ..safety import safe_segment
from ..uploads import read_upload

router = APIRouter(prefix="/api/keys", tags=["evaluation-keys"])

#: Where a key upload may arrive; the client SDK sends ``evaluation_keys`` by convention.
KEY_FORMS = ("evaluation_keys", "file", "key")


def resolve_version(task_name: str, ref: str) -> str:
    """Resolve an exact version id, a named alias, or a lifecycle alias to a version id.

    Exact ids win (an exact version whose id happens to be ``production`` is never shadowed);
    named aliases are resolved by the registry itself; lifecycle aliases (``production``,
    ``staging``, ``latest``, …) come from the task's ``aliases`` map.

    Raises:
        fastapi.HTTPException: 404 when the task or reference is unknown.
    """
    registry = HEModelRegistry(settings.registry_dir)
    safe_task = safe_segment(task_name, "task name")
    try:
        return registry.resolve_version(safe_task, ref)
    except KeyError as error:
        try:
            alias_target = registry.summary(safe_task)["aliases"].get(ref)
        except KeyError:
            alias_target = None
        if alias_target and alias_target in registry.versions(safe_task):
            return str(alias_target)
        raise not_found(str(error)) from error


def _registry_target(task_name: str, version: str) -> dict[str, Any] | None:
    registry = HEModelRegistry(settings.registry_dir)
    try:
        return registry.version_target(task_name, version)
    except KeyError:
        return None


def _registry_ciphertext_format(task_name: str, version: str) -> str | None:
    """Read the circuit's ciphertext format from its manifest (no circuit load)."""
    registry = HEModelRegistry(settings.registry_dir)
    try:
        manifest = json.loads(
            manifest_path(registry.bundle_path(task_name, version)).read_text(encoding="utf-8")
        )
    except (OSError, ValueError, KeyError):
        return None
    fhe = ((manifest.get("configuration") or {}).get("fhe") or {})
    value = fhe.get("ciphertext_format")
    return str(value) if value is not None else None


@router.post("/{task_name}/{ref}", status_code=201)
async def upload_key(task_name: str, ref: str, request: Request, principal=Depends(require_user())):
    """Upload a public evaluation key and bind it to ``(user, task, resolved version)``.

    Accepts ``multipart/form-data`` (field ``evaluation_keys`` or ``file``) or a raw
    ``application/octet-stream`` body. The body is streamed through
    :func:`api.uploads.read_upload`, so an oversized key is refused with 413 before it is
    buffered — evaluation keys are legitimately large, which is exactly why the cap is
    enforced while streaming.
    """
    version = resolve_version(task_name, ref)
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        unexpected = sorted({name for name, _ in form.multi_items()} - set(KEY_FORMS))
        if unexpected:
            raise unprocessable(
                "upload the serialized evaluation key only; unexpected multipart part(s): "
                + ", ".join(unexpected),
                reason="unexpected-key-part",
            )
        candidates = [
            form[name] for name in KEY_FORMS if form.get(name) is not None
        ]
        if len(candidates) != 1:
            raise unprocessable(
                "multipart body needs exactly one file part named 'evaluation_keys' "
                "(or 'file'/'key')",
                reason="missing-key-part",
            )
        upload = candidates[0]
        if not hasattr(upload, "read"):
            raise unprocessable(
                "multipart body needs one file part named 'evaluation_keys' (or 'file'/'key')",
                reason="missing-key-part",
            )
        payload = await read_upload(upload, label="evaluation key")
    elif content_type.startswith("application/octet-stream"):
        payload = await request.body()
    else:
        raise HTTPException(
            status_code=415,
            detail=(
                f"upload the serialized evaluation key as multipart/form-data or "
                f"application/octet-stream (got {content_type or 'no content type'!r})"
            ),
        )
    target = _registry_target(task_name, version) or {}
    ciphertext_format = _registry_ciphertext_format(task_name, version)
    try:
        record = await run_in_threadpool(
            key_store.put,
            principal.user_id if principal.user_id is not None else principal.username,
            task_name,
            version,
            payload,
            arch=target.get("arch"),
            ciphertext_format=ciphertext_format,
        )
    except KeyError_ as error:
        status = 413 if "limit is" in str(error) else 409
        raise HTTPException(status_code=status, detail=str(error)) from error
    audit.record(
        "evaluation_key.upload",
        principal=principal,
        task=task_name,
        version=version,
        alias=ref if ref != version else None,
        key_uid=record.key_uid,
        bytes=record.bytes,
        sha256=record.sha256,
    )
    return {
        "key_uid": record.key_uid,
        "model_version": version,
        "arch": record.arch,
        "ciphertext_format": record.ciphertext_format,
        "bytes": record.bytes,
        "sha256": record.sha256,
        "created_at": record.created_at,
        "expires_at": record.expires_at,
    }


@router.get("")
def list_keys(principal=Depends(require_user())) -> dict[str, Any]:
    """Every active key the caller owns, with its binding and expiry."""
    owner = principal.user_id if principal.user_id is not None else principal.username
    keys = key_store.list(owner)
    return {"keys": keys, "count": len(keys)}


@router.get("/{key_uid}")
def describe_key(key_uid: str, principal=Depends(require_user())) -> dict[str, Any]:
    """One key's binding (metadata only — the key bytes are never returned)."""
    record = key_store.find(key_uid)
    if record is None:
        raise not_found(f"no evaluation key {key_uid!r}")
    owner = principal.user_id if principal.user_id is not None else principal.username
    if str(record.user_id) != str(owner) and not principal.is_admin:
        raise HTTPException(status_code=403, detail="this key belongs to another user")
    return record.to_dict()


@router.delete("/{key_uid}")
def revoke_key(key_uid: str, principal=Depends(require_user())) -> dict[str, Any]:
    """Revoke and delete one of the caller's keys."""
    owner = principal.user_id if principal.user_id is not None else principal.username
    try:
        record = key_store.delete(key_uid, user_id=None if principal.is_admin else owner)
    except KeyError_ as error:
        raise not_found(str(error)) from error
    audit.record(
        "evaluation_key.revoke",
        principal=principal,
        task=record.task_name,
        version=record.model_version,
        key_uid=record.key_uid,
        bytes=record.bytes,
    )
    return {"revoked": record.to_dict()}
