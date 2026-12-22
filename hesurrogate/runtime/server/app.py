"""FastAPI host for the server-side FHE runtime (Phase 6.2).

Run it with::

    HESURROGATE_REGISTRY_ROOT=build/registry \\
    uvicorn --factory hesurrogate.runtime.server.app:_default_app --workers 4

``--workers`` and ``OMP_NUM_THREADS`` are the two knobs that decide encrypted-inference
latency. Each PBS is CPU-bound, so the usable rule is **one thread per worker** and
``workers ≈ physical cores``; more of either just oversubscribes. :func:`create_app`
pins the BLAS/OpenMP variables (``apply_thread_environment``) unless they are already set.

The routes accept ciphertexts only. A JSON body is answered with 415 and a pointer to the
client SDK — there is no code path that parses features on this side.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from hesurrogate import __version__
from hesurrogate.runtime.protocol import (
    MAX_FRAME_BYTES,
    MAX_PAYLOADS,
    ProtocolError,
    frame_response,
)
from hesurrogate.runtime.server.policy import assert_route_allowed, policy_payload
from hesurrogate.runtime.server.server import (
    ModelNotFound,
    RuntimePool,
    TargetMismatchError,
    apply_thread_environment,
    host_summary,
)

__all__ = ["create_app"]

_ROUTES = (
    "/api/health",
    "/api/models",
    "/api/models/{task_name}/{model_version}/client-specs",
    "/api/models/{task_name}/{model_version}/predict-fhe",
    "/api/policy",
)


def create_app(
    root: str | Path | None = None,
    *,
    threads: int = 1,
    device: str = "cpu",
    verify: bool = True,
    max_request_bytes: int = MAX_FRAME_BYTES,
) -> FastAPI:
    """Build the runtime app.

    Args:
        root: Registry root or any directory tree of ``.hebundle`` directories. Defaults
            to ``$HESURROGATE_REGISTRY_ROOT``; there is no implicit empty default because
            a server that silently serves nothing is worse than one that refuses to start.
        threads: Threads per PBS/BLAS operation; written into the environment.
        device: ``"cpu"`` or ``"cuda"``; checked against each bundle's target.
        verify: Verify bundle checksums on load.
        max_request_bytes: Cap on the parsed request body.

    Returns:
        A configured :class:`fastapi.FastAPI` application.

    Raises:
        FileNotFoundError: When no root is given or the root does not exist.
    """
    for path in _ROUTES:
        assert_route_allowed(path)
    resolved = root or os.environ.get("HESURROGATE_REGISTRY_ROOT")
    if resolved is None:
        raise FileNotFoundError(
            "pass root=... or set HESURROGATE_REGISTRY_ROOT to the registry directory"
        )
    environment = apply_thread_environment(threads)
    pool = RuntimePool(resolved, device=device, verify=verify)

    app = FastAPI(
        title="HESurrogate FHE runtime",
        version=__version__,
        description=(
            "Stateless encrypted inference. Clients fetch client-specs, encrypt on their "
            "side, and post ciphertexts; this service never receives plaintext features."
        ),
    )
    app.state.pool = pool
    app.state.runtime_environment = environment

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Liveness plus the deployment facts that explain latency."""
        return {
            "status": "ok",
            "version": __version__,
            "root": str(pool.root),
            "host": host_summary(device),
            "threads": environment,
            "max_request_bytes": max_request_bytes,
        }

    @app.get("/api/policy")
    def policy() -> dict[str, Any]:
        """Workflows this server refuses to run, and where they live instead."""
        return policy_payload(runtime="fhe-server")

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        """Every servable bundle with checksums, target and circuit counters."""
        return {"models": pool.models()}

    @app.get("/api/models/{task_name}/{model_version}/client-specs")
    def client_specs(task_name: str, model_version: str) -> Response:
        """Return ``client.zip`` + ``preprocessor.joblib`` + manifest as one archive."""
        try:
            server = pool.server(task_name, model_version)
            archive = server.client_specs_archive()
        except ModelNotFound as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except TargetMismatchError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return Response(
            content=archive,
            media_type="application/zip",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{task_name}-{model_version}-client-specs.zip"'
                )
            },
        )

    @app.post("/api/models/{task_name}/{model_version}/predict-fhe")
    async def predict_fhe(task_name: str, model_version: str, request: Request) -> Response:
        """Run the circuit on serialized ciphertexts and return serialized ciphertexts.

        The body is ``multipart/form-data`` with one ``evaluation_keys`` file and one or
        more ``payloads`` files (one ciphertext per row). Anything else — JSON, form
        fields, plaintext arrays — is refused before the runtime is touched.
        """
        content_type = request.headers.get("content-type", "").lower()
        if not content_type.startswith("multipart/form-data"):
            raise HTTPException(
                status_code=415,
                detail=(
                    "this endpoint accepts only multipart/form-data with serialized "
                    f"ciphertexts (got {content_type or 'no content type'!r}). Plaintext "
                    "features are refused by design; encrypt with "
                    "hesurrogate.runtime.client.HEModelClient.prepare_request()."
                ),
            )
        form = await request.form()
        upload = form.get("evaluation_keys")
        payload_uploads = form.getlist("payloads")
        if upload is None or not payload_uploads:
            raise HTTPException(
                status_code=400,
                detail="multipart body needs 'evaluation_keys' and at least one 'payloads' entry",
            )
        if len(payload_uploads) > MAX_PAYLOADS:
            raise HTTPException(
                status_code=413,
                detail=f"{len(payload_uploads)} payloads exceeds the limit of {MAX_PAYLOADS}",
            )
        try:
            evaluation_keys = await _read_upload(upload, max_request_bytes)
            payloads = [await _read_upload(item, max_request_bytes) for item in payload_uploads]
        except _PartTooLarge as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except ProtocolError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        total = len(evaluation_keys) + sum(len(payload) for payload in payloads)
        if total > max_request_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"request body is {total} bytes; the limit is {max_request_bytes}",
            )
        try:
            server = pool.server(task_name, model_version)
            outputs = server.run(evaluation_keys, payloads)
            body = frame_response(outputs)
        except ModelNotFound as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except TargetMismatchError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ProtocolError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except ValueError as error:  # runtime refusal (empty batch, non-bytes output)
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            # A body that is not a serialized ciphertext for this circuit makes concrete
            # raise RuntimeError ("Failed to deserialize TransportValue"). Client error.
            raise HTTPException(
                status_code=400,
                detail=f"the payload is not a serialized ciphertext for this circuit ({error})",
            ) from error
        return Response(
            content=body,
            media_type="application/octet-stream",
            headers={"X-HESurrogate-Rows": str(len(outputs))},
        )

    @app.exception_handler(ProtocolError)
    def protocol_error(_: Request, error: ProtocolError) -> JSONResponse:  # pragma: no cover
        return JSONResponse(status_code=400, content={"detail": str(error)})

    return app


class _PartTooLarge(ValueError):
    """A multipart part exceeds the configured body limit."""


async def _read_upload(upload: Any, limit: int) -> bytes:
    if not hasattr(upload, "read"):
        raise ProtocolError(
            "each multipart part must be a file upload; form fields are plaintext and are refused"
        )
    data = await upload.read()
    if not data:
        raise ProtocolError("a request part was empty")
    if len(data) > limit:
        raise _PartTooLarge(f"a request part is {len(data)} bytes; the limit is {limit}")
    return data


def _default_app() -> FastAPI:
    """Uvicorn entry point: configuration comes from the environment."""
    root = os.environ.get("HESURROGATE_REGISTRY_ROOT")
    if root is None:
        raise FileNotFoundError(
            "set HESURROGATE_REGISTRY_ROOT before starting the FHE runtime, or build the "
            "app explicitly with hesurrogate.runtime.server.app.create_app(root)"
        )
    return create_app(
        root,
        threads=int(os.environ.get("HESURROGATE_THREADS", "1")),
        device=os.environ.get("HESURROGATE_DEVICE", "cpu"),
        verify=os.environ.get("HESURROGATE_VERIFY", "1") != "0",
    )


#: ``uvicorn --factory hesurrogate.runtime.server.app:_default_app`` is the entry point;
#: importing this module does not start or configure a server.
