"""Standalone encrypted-inference server for one ``.hebundle`` (implementation plan §6.4).

``SKSurrogate.serve("model.bundle", host, port)`` has an FHE analogue here::

    from hesurrogate.serve_fhe import serve_fhe
    serve_fhe("build/toy.hebundle", host="127.0.0.1", port=8000)

The point of a standalone server is that it needs nothing from the control plane: no
registry, no database, no auth service, no job queue. It serves one compiled circuit and
keeps the uploaded evaluation keys in memory.

Protocol (deliberately dependency-free — no multipart parser, no ``python-multipart``):

* ``GET /health`` / ``GET /ready`` — liveness and the deployment facts that explain latency.
* ``GET /client-specs`` — the client-only archive (``client.zip`` + preprocessor + manifest).
* ``POST /keys`` — an ``application/octet-stream`` body of serialized evaluation keys;
  returns ``{"key_uid": ...}``. Keys are held in memory and capped (see :class:`KeyPolicy`).
* ``POST /predict-fhe`` — an ``application/octet-stream`` HEF1 frame
  (:func:`hesurrogate.runtime.protocol.frame_request`) evaluated with the key named by the
  ``X-Key-UID`` header, or with the keys carried inside the frame. The response is an HEF1
  frame of serialized ciphertexts.

Nothing here decrypts, and nothing here accepts a feature row: a JSON body is refused with
415. The secret key never leaves the client, so this process is honest about being unable to
read what it computes on.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response

from . import __version__
from .runtime.protocol import (
    MAX_FRAME_BYTES,
    ProtocolError,
    frame_response,
    parse_request,
)

__all__ = ["KeyPolicy", "create_app", "serve_fhe"]

#: What one in-memory key store accepts. Evaluation keys are large; a handful is plenty.
DEFAULT_MAX_KEYS = 8
DEFAULT_MAX_KEY_BYTES = 512 * 1024 * 1024


class KeyPolicy:
    """Caps for the in-memory key store.

    Args:
        max_keys: How many keys may be held at once (oldest is evicted? **no** — an upload
            beyond the cap is refused, because silently evicting the key another client is
            using is worse than a 413).
        max_key_bytes: Largest accepted key.
        ttl_seconds: How long a key stays usable; ``0`` disables expiry.
    """

    def __init__(
        self,
        *,
        max_keys: int = DEFAULT_MAX_KEYS,
        max_key_bytes: int = DEFAULT_MAX_KEY_BYTES,
        ttl_seconds: int = 24 * 3600,
    ) -> None:
        self.max_keys = int(max_keys)
        self.max_key_bytes = int(max_key_bytes)
        self.ttl_seconds = int(ttl_seconds)


class _KeyVault:
    """Bounded, expiring, in-memory store of public evaluation keys."""

    def __init__(self, policy: KeyPolicy) -> None:
        self.policy = policy
        self._keys: dict[str, tuple[bytes, float]] = {}

    def sweep(self) -> None:
        if not self.policy.ttl_seconds:
            return
        cutoff = time.time() - self.policy.ttl_seconds
        for uid in [uid for uid, (_, created) in self._keys.items() if created < cutoff]:
            self._keys.pop(uid, None)

    def put(self, payload: bytes) -> str:
        self.sweep()
        if not payload:
            raise ValueError("the uploaded evaluation key is empty")
        if len(payload) > self.policy.max_key_bytes:
            raise ValueError(
                f"the evaluation key is {len(payload)} bytes; the limit is "
                f"{self.policy.max_key_bytes}"
            )
        if len(self._keys) >= self.policy.max_keys:
            raise ValueError(
                f"{len(self._keys)} keys are already stored (limit {self.policy.max_keys}); "
                "restart the server or revoke one"
            )
        key_uid = uuid.uuid4().hex
        self._keys[key_uid] = (payload, time.time())
        return key_uid

    def get(self, key_uid: str) -> bytes | None:
        self.sweep()
        entry = self._keys.get(key_uid)
        return None if entry is None else entry[0]

    def delete(self, key_uid: str) -> bool:
        return self._keys.pop(key_uid, None) is not None

    def usage(self) -> dict[str, Any]:
        self.sweep()
        return {
            "keys": len(self._keys),
            "bytes": sum(len(payload) for payload, _ in self._keys.values()),
            "max_keys": self.policy.max_keys,
            "ttl_seconds": self.policy.ttl_seconds,
        }


def create_app(
    bundle_path: str | Path,
    *,
    device: str = "cpu",
    verify: bool = True,
    policy: KeyPolicy | None = None,
) -> FastAPI:
    """Build the standalone serving app for one ``.hebundle`` directory.

    Args:
        bundle_path: A compiled ``.hebundle`` directory.
        device: ``"cpu"`` or ``"cuda"``; checked against the bundle's recorded target.
        verify: Verify every artifact digest while loading the circuit.
        policy: Key caps (see :class:`KeyPolicy`).

    Returns:
        A :class:`fastapi.FastAPI` application.

    Raises:
        FileNotFoundError: When ``bundle_path`` is not a bundle directory.
    """
    from .runtime.server.server import HEModelServer, host_summary

    path = Path(bundle_path)
    if not path.is_dir():
        raise FileNotFoundError(f"{bundle_path!r} is not a .hebundle directory")
    server = HEModelServer(path, device=device, verify=verify)
    vault = _KeyVault(policy or KeyPolicy())
    app = FastAPI(
        title="HESurrogate standalone FHE server",
        version=__version__,
        description=(
            "One compiled circuit, ciphertexts in and ciphertexts out. Evaluation keys are "
            "public halves held in memory; the secret key never reaches this process."
        ),
    )
    app.state.server = server
    app.state.vault = vault

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "bundle": str(path),
            "host": host_summary(device),
            "keys": vault.usage(),
        }

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        metadata = server.metadata()
        return {
            "status": "ready",
            "task_name": metadata.get("task_name"),
            "model_version": metadata.get("model_version"),
            "target": metadata.get("target"),
            "verified": metadata.get("verified"),
        }

    @app.get("/client-specs")
    def client_specs() -> Response:
        archive = server.client_specs_archive()
        return Response(
            content=archive,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="client-specs.zip"'},
        )

    @app.post("/keys", status_code=201)
    async def upload_key(request: Request) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        if "octet-stream" not in content_type:
            raise HTTPException(
                status_code=415,
                detail=(
                    "upload the serialized evaluation key as application/octet-stream "
                    f"(got {content_type or 'no content type'!r})"
                ),
            )
        payload = await request.body()
        try:
            key_uid = vault.put(payload)
        except ValueError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        return {"key_uid": key_uid, "bytes": len(payload), **vault.usage()}

    @app.delete("/keys/{key_uid}")
    def revoke_key(key_uid: str) -> dict[str, Any]:
        if not vault.delete(key_uid):
            raise HTTPException(status_code=404, detail=f"no evaluation key {key_uid!r}")
        return {"revoked": key_uid, **vault.usage()}

    @app.post("/predict-fhe")
    async def predict(request: Request, x_key_uid: str | None = Header(default=None)) -> Response:
        content_type = request.headers.get("content-type", "").lower()
        if "octet-stream" not in content_type:
            raise HTTPException(
                status_code=415,
                detail=(
                    "this endpoint accepts only an application/octet-stream HEF1 frame of "
                    f"serialized ciphertexts (got {content_type or 'no content type'!r}). "
                    "Plaintext features are refused by design."
                ),
            )
        body = await request.body()
        if len(body) > MAX_FRAME_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"request body is {len(body)} bytes; the limit is {MAX_FRAME_BYTES}",
            )
        try:
            inline_keys, payloads = parse_request(body)
        except ProtocolError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        evaluation_keys = inline_keys
        if x_key_uid:
            stored = vault.get(x_key_uid)
            if stored is None:
                raise HTTPException(
                    status_code=410, detail=f"evaluation key {x_key_uid!r} is unknown or expired"
                )
            if inline_keys:
                raise HTTPException(
                    status_code=409,
                    detail="supply either X-Key-UID or inline keys in the frame, not both",
                )
            evaluation_keys = stored
        if not evaluation_keys:
            raise HTTPException(
                status_code=400,
                detail="no evaluation keys: send them in the frame or upload them to /keys "
                "and pass X-Key-UID",
            )
        started = time.perf_counter()
        try:
            outputs = server.run(evaluation_keys, payloads)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            # Not a serialized ciphertext for this circuit: a client error, not a 500.
            raise HTTPException(
                status_code=400,
                detail=f"the payload is not a serialized ciphertext for this circuit ({error})",
            ) from error
        elapsed = (time.perf_counter() - started) * 1000.0
        return Response(
            content=frame_response(outputs),
            media_type="application/octet-stream",
            headers={
                "X-HESurrogate-Rows": str(len(outputs)),
                "X-FHE-Execution-Ms": f"{elapsed:.3f}",
            },
        )

    return app


def serve_fhe(
    bundle_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    device: str = "cpu",
    verify: bool = True,
    threads: int = 1,
    **uvicorn_kwargs: Any,
) -> None:
    """Serve one ``.hebundle`` over HTTP (blocking; mirrors SKSurrogate's ``serve``).

    Args:
        bundle_path: The compiled bundle directory.
        host: Bind address. ``127.0.0.1`` by default: publishing a circuit on all interfaces
            is a deployment decision, not a default.
        port: Bind port.
        device: ``cpu``/``cuda``.
        verify: Verify artifact digests before serving.
        threads: Threads per PBS/BLAS operation (pinned into the environment).
        **uvicorn_kwargs: Forwarded to ``uvicorn.run`` (``log_level``, ``workers``…).

    Raises:
        ImportError: When ``uvicorn`` is not installed — named, with the extra that has it.
    """
    try:
        import uvicorn
    except ModuleNotFoundError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "serve_fhe needs the 'api' extra: pip install 'hesurrogate[api]' (provides uvicorn)"
        ) from error
    from .runtime.server.server import apply_thread_environment

    apply_thread_environment(threads)
    app = create_app(bundle_path, device=device, verify=verify)
    uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)


def _default_app() -> FastAPI:
    """Uvicorn factory entry point: ``HESURROGATE_BUNDLE`` names the bundle to serve."""
    bundle = os.environ.get("HESURROGATE_BUNDLE")
    if not bundle:
        raise FileNotFoundError(
            "set HESURROGATE_BUNDLE to a .hebundle directory, or call "
            "hesurrogate.serve_fhe.create_app(path)"
        )
    return create_app(
        bundle,
        device=os.environ.get("HESURROGATE_DEVICE", "cpu"),
        verify=os.environ.get("HESURROGATE_VERIFY", "1") != "0",
    )
