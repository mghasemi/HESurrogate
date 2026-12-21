"""Hybrid HTTP runtime on concrete's hybrid contract, with key lifecycle limits.

concrete's ``HybridFHEModelServer`` defines the wire contract a hybrid client speaks:

============================  ==================================================
``GET  /list_shapes``         fields ``model_name``, ``module_name``
``GET  /get_client``          + ``input_shape``; returns ``client.zip`` bytes
``POST /add_key``             multipart ``key`` + the three fields; returns ``{"uid"}``
``POST /compute``             multipart ``model_input`` + ``uid`` + fields; bytes back
============================  ==================================================

The contract is **stateful**: ``/add_key`` writes evaluation keys to disk and ``/compute``
loads them by ``uid``. A raw ``HybridFHEModelServer`` therefore lets any caller fill the
disk. This module wraps it with a key policy — per-instance key directory, per-key and
total byte caps, key-count cap, TTL sweep on every request, and refusal of unknown
module/shape pairs — and keeps the ciphertext path free of plaintext parsing (bodies are
opaque bytes; there is no feature route).

Boundary: server side. The runtime never sees plaintext features or a private key; the
evaluation keys it stores are public FHE parameters.
"""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response

__all__ = [
    "HybridRuntime",
    "HybridRuntimeError",
    "KeyPolicy",
    "LimitExceededError",
    "UnknownKeyError",
    "UnknownResourceError",
    "create_hybrid_app",
]

#: A PBS-bearing segment's bootstrap keys measured ~248 MB on this stack (Phase 6).
_DEFAULT_MAX_KEY_BYTES = 512 * 1024 * 1024
_DEFAULT_MAX_TOTAL_BYTES = 4 * 1024**3
_DEFAULT_MAX_KEYS = 1024
_DEFAULT_TTL_SECONDS = 3600.0
_DEFAULT_MAX_INPUT_BYTES = 16 * 1024 * 1024


class HybridRuntimeError(RuntimeError):
    """A hybrid request is malformed, unknown, or exceeds a configured limit."""


class UnknownResourceError(HybridRuntimeError):
    """The requested model/module/shape, or the key uid, is not served."""


class UnknownKeyError(UnknownResourceError):
    """The key uid was never uploaded, or its TTL expired."""


class LimitExceededError(HybridRuntimeError):
    """A key or ciphertext exceeds the configured size/count budget."""


@dataclass
class KeyPolicy:
    """Limits applied to evaluation keys uploaded through ``/add_key``.

    Attributes:
        ttl_seconds: Age after which a key is swept on the next request.
        max_key_bytes: Largest single key accepted.
        max_total_bytes: Largest total key footprint held at any time.
        max_keys: Largest number of live keys.
        max_input_bytes: Largest ``model_input`` accepted by ``/compute``.
    """

    ttl_seconds: float = _DEFAULT_TTL_SECONDS
    max_key_bytes: int = _DEFAULT_MAX_KEY_BYTES
    max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES
    max_keys: int = _DEFAULT_MAX_KEYS
    max_input_bytes: int = _DEFAULT_MAX_INPUT_BYTES


class HybridRuntime:
    """Serve the compiled segments of one hybrid bundle.

    Args:
        bundle_path: ``.hybridbundle`` directory. Concrete's server scans its children as
            models, so the circuit tree must sit under ``<model_name>/`` (the bundle layer
            writes it that way).
        key_root: Directory that holds uploaded evaluation keys. A per-instance
            subdirectory is created and removed on :meth:`close`.
        policy: Key and input limits.
        model_names: Restrict which model directories may be served (default: all).
    """

    def __init__(
        self,
        bundle_path: str | Path,
        *,
        key_root: str | Path,
        policy: KeyPolicy | None = None,
        model_names: list[str] | None = None,
    ) -> None:
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.is_dir():
            raise FileNotFoundError(f"hybrid bundle not found: {self.bundle_path}")
        self.policy = policy or KeyPolicy()
        self.key_path = Path(key_root) / uuid.uuid4().hex
        self.key_path.mkdir(parents=True)
        self._lock = threading.Lock()
        self._model_names = list(model_names or [])
        from concrete.ml.torch.hybrid_model import HybridFHEModelServer

        self._server = HybridFHEModelServer(
            key_path=self.key_path, model_dir=self.bundle_path, logger=None
        )
        if self._model_names:
            missing = [name for name in self._model_names if name not in self._server.modules]
            if missing:
                raise UnknownResourceError(
                    f"model names not found in {self.bundle_path}: {missing}; "
                    f"available: {sorted(self._server.modules)}"
                )

    # ------------------------------------------------------------------ state
    def models(self) -> list[str]:
        """Model names the runtime can serve."""
        return sorted(self._server.modules)

    def _check(self, model_name: str, module_name: str | None, input_shape: str | None) -> None:
        if self._model_names and model_name not in self._model_names:
            raise UnknownResourceError(f"model {model_name!r} is not served by this runtime")
        try:
            self._server.check_inputs(model_name, module_name, input_shape)
        except ValueError as error:
            raise UnknownResourceError(str(error)) from error

    def sweep(self) -> int:
        """Delete expired keys; returns how many were removed."""
        deadline = time.time() - float(self.policy.ttl_seconds)
        removed = 0
        for path in self.key_path.iterdir():
            try:
                if path.is_file() and path.stat().st_mtime < deadline:
                    path.unlink()
                    removed += 1
            except FileNotFoundError:  # pragma: no cover - raced with another sweep
                continue
        return removed

    def key_usage(self) -> dict[str, int]:
        """Live key count and bytes (after a sweep)."""
        self.sweep()
        files = [path for path in self.key_path.iterdir() if path.is_file()]
        return {"keys": len(files), "bytes": sum(path.stat().st_size for path in files)}

    # ----------------------------------------------------------------- routes
    def list_modules(self, model_name: str) -> list[str]:
        """Module names for a model."""
        self._check(model_name, None, None)
        return sorted(self._server.modules[model_name])

    def list_shapes(self, model_name: str, module_name: str) -> list[str]:
        """Shape keys compiled for one module."""
        self._check(model_name, module_name, None)
        return sorted(self._server.modules[model_name][module_name])

    def client_spec(self, model_name: str, module_name: str, input_shape: str) -> Path:
        """Path of the ``client.zip`` for one module/shape."""
        self._check(model_name, module_name, input_shape)
        path = Path(self._server.get_client(model_name, module_name, input_shape))
        if not path.is_file():
            raise UnknownResourceError(f"client specs missing for {module_name}/{input_shape}")
        return path

    def add_key(
        self, key: bytes, model_name: str, module_name: str, input_shape: str
    ) -> dict[str, str]:
        """Validate and persist an evaluation key; returns its uid."""
        if not key:
            raise HybridRuntimeError("empty evaluation key")
        if len(key) > self.policy.max_key_bytes:
            raise LimitExceededError(
                f"evaluation key is {len(key)} bytes, above the {self.policy.max_key_bytes} "
                "byte limit"
            )
        self._check(model_name, module_name, input_shape)
        with self._lock:
            usage = self.key_usage()
            if usage["keys"] >= self.policy.max_keys:
                raise LimitExceededError(
                    f"key limit reached ({self.policy.max_keys}); wait for the TTL sweep"
                )
            if usage["bytes"] + len(key) > self.policy.max_total_bytes:
                raise LimitExceededError(
                    f"key storage limit reached ({self.policy.max_total_bytes} bytes); "
                    "wait for the TTL sweep"
                )
            return dict(self._server.add_key(key, model_name, module_name, input_shape))

    def compute(
        self, model_input: bytes, uid: str, model_name: str, module_name: str, input_shape: str
    ) -> bytes:
        """Run one segment circuit over a ciphertext."""
        if not model_input:
            raise HybridRuntimeError("empty ciphertext")
        if len(model_input) > self.policy.max_input_bytes:
            raise LimitExceededError(
                f"ciphertext is {len(model_input)} bytes, above the "
                f"{self.policy.max_input_bytes} byte limit"
            )
        self._check(model_name, module_name, input_shape)
        with self._lock:
            self.sweep()
            key_file = self.key_path / str(uid)
            if not key_file.is_file():
                raise UnknownKeyError(
                    f"unknown or expired key uid {uid!r}; call /add_key again"
                )
            try:
                return self._server.compute(
                    model_input=model_input,
                    uid=str(uid),
                    model_name=model_name,
                    module_name=module_name,
                    input_shape=input_shape,
                )
            except ValueError as error:
                raise UnknownResourceError(str(error)) from error

    def close(self) -> None:
        """Remove this instance's key directory."""
        shutil.rmtree(self.key_path, ignore_errors=True)


def create_hybrid_app(
    bundle_path: str | Path,
    *,
    key_root: str | Path,
    policy: KeyPolicy | None = None,
    model_names: list[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app that speaks concrete's hybrid contract at the root.

    The client's ``server_remote_address`` is this app's base URL: concrete appends
    ``/list_shapes``, ``/get_client``, ``/add_key`` and ``/compute`` itself.

    Args:
        bundle_path: ``.hybridbundle`` directory.
        key_root: Parent directory for uploaded evaluation keys.
        policy: Key/input limits (see :class:`KeyPolicy`).
        model_names: Optional allow-list of model names.

    Returns:
        A FastAPI application with ``/health``, ``/list_modules``, ``/list_shapes``,
        ``/get_client``, ``/add_key`` and ``/compute``.
    """
    runtime = HybridRuntime(
        bundle_path, key_root=key_root, policy=policy, model_names=model_names
    )
    app = FastAPI(title="HESurrogate hybrid runtime", version="0.1.0")
    app.state.hybrid_runtime = runtime

    async def fields(request: Request) -> dict[str, str]:
        """concrete sends GET fields as a urlencoded body (``requests.get(data=...)``)."""
        values = {key: str(value) for key, value in request.query_params.items()}
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("application/x-www-form-urlencoded"):
            form = await request.form()
            values.update({key: str(value) for key, value in form.items()})
        return values

    def failure(error: HybridRuntimeError) -> HTTPException:
        if isinstance(error, UnknownKeyError):
            return HTTPException(status_code=410, detail=str(error))
        if isinstance(error, UnknownResourceError):
            return HTTPException(status_code=404, detail=str(error))
        if isinstance(error, LimitExceededError):
            return HTTPException(status_code=413, detail=str(error))
        return HTTPException(status_code=422, detail=str(error))

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness plus what this runtime serves and how much it is holding."""
        return {
            "ok": True,
            "structure": "hybrid",
            "models": runtime.models(),
            "keys": runtime.key_usage(),
            "policy": {
                "ttl_seconds": runtime.policy.ttl_seconds,
                "max_key_bytes": runtime.policy.max_key_bytes,
                "max_total_bytes": runtime.policy.max_total_bytes,
                "max_keys": runtime.policy.max_keys,
            },
        }

    @app.get("/list_modules")
    async def list_modules(request: Request) -> list[str]:
        """Module names for ``model_name``."""
        model_name = (await fields(request)).get("model_name", "")
        if not model_name:
            raise HTTPException(status_code=422, detail="missing model_name")
        try:
            return runtime.list_modules(model_name)
        except HybridRuntimeError as error:
            raise failure(error) from error

    @app.get("/list_shapes")
    async def list_shapes(request: Request) -> list[str]:
        """Shape keys for ``model_name``/``module_name``."""
        values = await fields(request)
        model_name = values.get("model_name", "")
        module_name = values.get("module_name", "")
        if not (model_name and module_name):
            raise HTTPException(status_code=422, detail="missing model_name/module_name")
        try:
            return runtime.list_shapes(model_name, module_name)
        except HybridRuntimeError as error:
            raise failure(error) from error

    @app.get("/get_client")
    async def get_client(request: Request) -> FileResponse:
        """Return the ``client.zip`` for one module/shape."""
        values = await fields(request)
        model_name = values.get("model_name", "")
        module_name = values.get("module_name", "")
        input_shape = values.get("input_shape", "")
        if not (model_name and module_name and input_shape):
            raise HTTPException(
                status_code=422, detail="missing model_name/module_name/input_shape"
            )
        try:
            path = runtime.client_spec(model_name, module_name, input_shape)
        except HybridRuntimeError as error:
            raise failure(error) from error
        return FileResponse(path, media_type="application/zip", filename="client.zip")

    @app.post("/add_key")
    async def add_key(request: Request) -> dict[str, str]:
        """Store an evaluation key (multipart ``key`` plus model/module/shape fields)."""
        form = await request.form()
        upload = form.get("key")
        payload = await upload.read() if hasattr(upload, "read") else b""
        try:
            return runtime.add_key(
                payload,
                str(form.get("model_name") or ""),
                str(form.get("module_name") or ""),
                str(form.get("input_shape") or ""),
            )
        except HybridRuntimeError as error:
            raise failure(error) from error

    @app.post("/compute")
    async def compute(request: Request) -> Response:
        """Run one segment over a ciphertext (multipart ``model_input`` plus fields)."""
        form = await request.form()
        upload = form.get("model_input")
        payload = await upload.read() if hasattr(upload, "read") else b""
        try:
            result = runtime.compute(
                payload,
                str(form.get("uid") or ""),
                str(form.get("model_name") or ""),
                str(form.get("module_name") or ""),
                str(form.get("input_shape") or ""),
            )
        except HybridRuntimeError as error:
            raise failure(error) from error
        return Response(content=result, media_type="application/octet-stream")

    return app