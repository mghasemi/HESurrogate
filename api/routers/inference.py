"""Zero-trust encrypted inference (plan §6.1, §6.2, §6.3).

The serving plane in three rules:

1. **Client specs, not weights.** ``GET /api/models/{task}/{ref}/client-specs`` returns the
   client-only archive (``client.zip`` + ``preprocessor.joblib`` + manifest). ``server.zip``
   never leaves the server, because a client that can run the circuit locally has no reason
   to stay private — and shipping weights to satisfy a full-bundle verifier is the wrong
   trade.
2. **Ciphertexts, not features.** ``POST /api/inference/{task}/{ref}/predict-fhe`` accepts
   multipart parts that are serialized ciphertexts. A JSON body is refused with 415 and a
   pointer to the client SDK; there is no code path here that parses a feature row, and the
   audit log records sizes and digests only.
3. **Key binding, not key soup.** A stored evaluation key is bound to
   ``(user, task, resolved version)``. A key for another version is a 409, not a wrong answer.

``{ref}`` resolves through :class:`~hesurrogate.bundle.registry.HEModelRegistry`: an exact
version id or a lifecycle alias such as ``production``. The response says which version
actually answered (``X-Model-Version``) and how long the circuit took
(``X-FHE-Execution-Ms``).
"""

from __future__ import annotations

import threading
import time
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response

from hesurrogate.runtime.protocol import (
    MAX_FRAME_BYTES,
    MAX_PAYLOADS,
    ProtocolError,
    frame_response,
)
from hesurrogate.runtime.server.server import (
    ModelNotFound,
    RuntimePool,
    TargetMismatchError,
    host_summary,
)

from ..config import settings
from ..deps import not_found, require_user
from ..keystore import KeyError_, key_store
from .keys import resolve_version

router = APIRouter(tags=["inference"])

#: One runtime pool per registry root, cached: loading a circuit is the expensive part.
_POOLS: dict[str, RuntimePool] = {}
_POOL_LOCK = threading.Lock()


def _pool() -> RuntimePool:
    key = str(settings.registry_dir)
    with _POOL_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = RuntimePool(key)
            _POOLS[key] = pool
        return pool


def _owner(principal) -> Any:
    return principal.user_id if principal.user_id is not None else principal.username


@router.get("/api/models/{task_name}/{ref}/client-specs")
def client_specs(task_name: str, ref: str) -> Response:
    """The client-only archive for one version (``client.zip`` + preprocessor + manifest).

    Public in the sense of requiring authentication but not a stored key: a client must be
    able to fetch the specs *in order to* generate its keypair. The archive is verified
    against the manifest before it is built.
    """
    version = resolve_version(task_name, ref)
    try:
        archive = _pool().server(task_name, version).client_specs_archive()
    except ModelNotFound as error:
        raise not_found(str(error)) from error
    except TargetMismatchError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except FileNotFoundError as error:
        raise not_found(str(error)) from error
    return Response(
        content=archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{task_name}-{version}-client-specs.zip"'
            ),
            "X-Model-Version": version,
        },
    )


@router.get("/api/models")
def models() -> dict[str, Any]:
    """Every servable bundle, with checksums, target and circuit counters."""
    return {"models": _pool().models(), "host": host_summary("cpu")}


@router.post("/api/inference/{task_name}/{ref}/predict-fhe")
async def predict_fhe(
    task_name: str,
    ref: str,
    request: Request,
    x_key_uid: str | None = Header(default=None, alias="X-Key-UID"),
    principal=Depends(require_user()),
) -> Response:
    """Evaluate the circuit on serialized ciphertexts and return serialized ciphertexts.

    Body: ``multipart/form-data`` with one or more ``payloads`` files (one ciphertext per
    row) and **either** a ``key_uid`` field/header naming a key from :mod:`api.routers.keys`
    **or** an inline ``evaluation_keys`` part. Supplying both is a 409: a request must not be
    ambiguous about which key it used.
    """
    version = resolve_version(task_name, ref)
    content_type = request.headers.get("content-type", "").lower()
    if not content_type.startswith("multipart/form-data"):
        raise HTTPException(
            status_code=415,
            detail=(
                "this endpoint accepts only multipart/form-data with serialized ciphertexts "
                f"(got {content_type or 'no content type'!r}). Plaintext features are "
                "refused by design; encrypt with "
                "hesurrogate.runtime.client.HEModelClient.prepare_request()."
            ),
        )
    form = await request.form()
    payload_uploads = form.getlist("payloads")
    if not payload_uploads:
        raise HTTPException(
            status_code=400, detail="multipart body needs at least one 'payloads' part"
        )
    if len(payload_uploads) > MAX_PAYLOADS:
        raise HTTPException(
            status_code=413,
            detail=f"{len(payload_uploads)} payloads exceeds the limit of {MAX_PAYLOADS}",
        )

    stored_uid = (form.get("key_uid") or x_key_uid or "").strip() or None
    inline_keys = form.get("evaluation_keys")
    if stored_uid and inline_keys is not None:
        raise HTTPException(
            status_code=409,
            detail="supply either a stored key_uid or an inline evaluation_keys part, not both",
        )
    if not stored_uid and inline_keys is None:
        raise HTTPException(
            status_code=400,
            detail="supply a key_uid (see POST /api/keys) or an inline evaluation_keys part",
        )

    try:
        payloads = [await _read_part(item, MAX_FRAME_BYTES) for item in payload_uploads]
        if stored_uid:
            record, evaluation_keys = key_store.get(stored_uid)
            if str(record.user_id) != str(_owner(principal)) and not principal.is_admin:
                raise HTTPException(
                    status_code=403, detail="this evaluation key belongs to another user"
                )
            if record.model_version != version:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"this evaluation key is bound to version {record.model_version!r}, "
                        f"but {ref!r} resolves to {version!r}; a key from another circuit "
                        "cannot evaluate this one"
                    ),
                )
        else:
            evaluation_keys = await _read_part(inline_keys, MAX_FRAME_BYTES)
    except KeyError_ as error:
        raise not_found(str(error)) from error
    except ProtocolError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    total = len(evaluation_keys) + sum(len(item) for item in payloads)
    if total > MAX_FRAME_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"request body is {total} bytes; the limit is {MAX_FRAME_BYTES}",
        )

    started = time.perf_counter()
    try:
        outputs = _pool().server(task_name, version).run(evaluation_keys, payloads)
        body = frame_response(outputs)
    except ModelNotFound as error:
        raise not_found(str(error)) from error
    except TargetMismatchError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ProtocolError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        # concrete raises RuntimeError ("Failed to deserialize TransportValue") for bytes
        # that are not a serialized ciphertext for this circuit. That is a client error,
        # not a server fault, so it must not surface as a 500.
        raise HTTPException(
            status_code=400,
            detail=(
                "the payload is not a serialized ciphertext for this circuit "
                f"({type(error).__name__}: {error})"
            ),
        ) from error
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return Response(
        content=body,
        media_type="application/octet-stream",
        headers={
            "X-Model-Version": version,
            "X-HESurrogate-Rows": str(len(outputs)),
            "X-FHE-Execution-Ms": f"{elapsed_ms:.3f}",
            "X-Request-ID": getattr(request.state, "request_id", ""),
        },
    )


async def _read_part(upload: Any, limit: int) -> bytes:
    """Read one multipart part as opaque bytes; a form field is refused, not parsed."""
    if not hasattr(upload, "read"):
        raise ProtocolError(
            "each multipart part must be a file upload; a text field is plaintext and is refused"
        )
    data = await upload.read()
    if not data:
        raise ProtocolError("a request part was empty")
    if len(data) > limit:
        raise ProtocolError(f"a request part is {len(data)} bytes; the limit is {limit}")
    return data
