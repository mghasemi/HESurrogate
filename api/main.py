"""FastAPI app factory for the HESurrogate control-plane API.

Launch it as a factory:

    uvicorn api.main:create_app --factory

This is a **host application**, not part of the installed library: it imports FastAPI and
is not imported by ``hesurrogate``. It has three layers of routes over one process:

* the control plane (datasets, experiments, compilation, bundles, evaluation, gates,
  registry, keys) — plaintext search and ``fhe="simulate"`` evaluation;
* the FHE serving plane (``/api/inference``), which accepts ciphertexts and public
  evaluation keys only, never a feature row;
* the Phase-6 dashboard and the mounted runtime at ``/runtime`` (a separate app, so the
  dashboard's client-specs links work in a single process).

Authentication is opt-in and has two layers (see :mod:`api.auth`):

* **Identity** — browser sessions (``HttpOnly`` cookie), per-user API keys
  (``X-API-Key`` / ``Bearer``), or the shared ``HESURROGATE_API_KEY``, which resolves to
  an admin-equivalent break-glass principal.
* **Enforcement** — with neither a shared key nor ``HESURROGATE_REQUIRE_AUTH`` the API is
  open (local single-user use) and every request runs as the anonymous principal. When
  either is configured, every ``/api`` route except ``/api/health``,
  ``/api/auth/status`` and ``/api/auth/login`` needs a valid identity, and the
  OpenAPI/docs routes are gated with it.

Every error leaves through one envelope — ``{detail, status, error, request_id}`` — so a
client can branch on ``error`` without parsing prose, and an operator can quote
``request_id`` from a log line.
"""

from __future__ import annotations

import hmac
import logging
import os
import uuid
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from hesurrogate import __version__

from . import auth, compute, ratelimit
from . import logs as log_capture
from .auth import ANONYMOUS, SESSION_COOKIE, STATIC_KEY, Principal
from .config import _flag, settings
from .experiments import ExperimentStore
from .jobs import job_manager
from .routers import auth as auth_router
from .routers import bundles as bundles_router
from .routers import compilation as compilation_router
from .routers import datasets as datasets_router
from .routers import design as design_router
from .routers import evaluation as evaluation_router
from .routers import experiments as experiments_router
from .routers import explain as explain_router
from .routers import federation as federation_router
from .routers import gates as gates_router
from .routers import health as health_router
from .routers import inference as inference_router
from .routers import jobs as jobs_router
from .routers import keys as keys_router
from .routers import legacy
from .routers import logs as logs_router
from .routers import projects as projects_router
from .routers import registry as registry_router
from .routers import reports as reports_router
from .routers import sensitivity as sensitivity_router
from .routers import tasks as tasks_router
from .safety import UnsafeName

__all__ = ["create_app", "create_control_plane"]

LOGGER = logging.getLogger("hesurrogate.api")

#: Routes an unauthenticated caller may still reach (the login flow itself).
ANONYMOUS_API_PATHS = frozenset({"/api/health", "/api/auth/status", "/api/auth/login"})

#: Stable machine-readable name for each status the API produces on purpose.
ERROR_CODES = {
    400: "bad_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "unprocessable_entity",
    429: "rate_limited",
    500: "internal_error",
    501: "not_implemented",
    504: "timeout",
}


def _check_auth_settings() -> None:
    """Validate the auth configuration and bootstrap the first administrator.

    Two failure modes matter: no credential at all (open to anyone who can reach the
    port — fine locally, dangerous once published), and ``HESURROGATE_REQUIRE_AUTH`` set
    with nothing to authenticate against (the process would lock itself out, so it
    refuses to start).
    """
    require_auth = _flag(os.environ.get("HESURROGATE_REQUIRE_AUTH"))
    auth.bootstrap_from_env()
    has_users = auth.store().count_users() > 0
    if require_auth and settings.api_key is None and not has_users:
        raise RuntimeError(
            "HESURROGATE_REQUIRE_AUTH is set but no credential is configured, so the "
            "control plane would lock itself out. Set HESURROGATE_API_KEY (shared "
            "break-glass key), or bootstrap an administrator with "
            "HESURROGATE_ADMIN_USERNAME and HESURROGATE_ADMIN_PASSWORD, or create one "
            "with `python -m api.auth create-admin`."
        )
    if not settings.auth_enforced:
        LOGGER.warning(
            "API authentication disabled (no HESURROGATE_API_KEY, no "
            "HESURROGATE_REQUIRE_AUTH): every /api endpoint except /api/health is open "
            "to any client that can reach this process. Set HESURROGATE_REQUIRE_AUTH "
            "and create an account when the port may be exposed beyond localhost."
        )


def _cors_origins() -> list[str]:
    """Extra browser origins allowed to call the API (``HESURROGATE_API_CORS_ORIGINS``).

    Local development needs no entry: the ``allow_origin_regex`` passed to
    ``CORSMiddleware`` already allows ``localhost`` / ``127.0.0.1`` on any port. Starlette
    matches ``allow_origins`` exactly, so a wildcard such as ``http://localhost:*`` would
    never match anything.
    """
    return list(settings.cors_origins)


class AuthMiddleware:
    """Resolve every HTTP/WebSocket request to a principal and enforce it.

    Implemented as a pure-ASGI middleware (rather than a FastAPI dependency) so it covers
    the WebSocket job stream too, and so no route can be registered without it.
    Resolution order:

    1. ``X-API-Key`` header or ``Authorization: Bearer`` — the shared break-glass key
       first, then a per-user API key.
    2. The session cookie (browser UI), stored only as a SHA-256 digest.
    3. On WebSocket handshakes only: an ``api_key`` query parameter, because browsers
       cannot set custom headers on ``new WebSocket(...)``.

    When enforcement is on, unauthenticated requests to ``/api`` (other than the login
    flow) and to the schema/docs routes are rejected — 401 on HTTP, close code 1008 on
    WebSocket. Static SPA assets stay readable so the login form can load.
    """

    #: Non-``/api`` routes that reveal or exercise the API surface.
    PROTECTED_SCHEMA_PATHS = frozenset(
        {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    )

    #: Methods that change state and therefore need CSRF protection when the credential is
    #: a cookie (browsers attach cookies automatically).
    MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _header(headers, name: str) -> str:
        target = name.lower().encode("latin-1")
        for key, value in headers or []:
            if key.lower() == target:
                return value.decode("latin-1")
        return ""

    @classmethod
    def _supplied_secret(cls, scope) -> str:
        supplied = cls._header(scope.get("headers"), "x-api-key")
        authorization = cls._header(scope.get("headers"), "authorization")
        if authorization.lower().startswith("bearer "):
            supplied = supplied or authorization[7:].strip()
        if scope["type"] == "websocket":
            for param, value in parse_qsl(scope.get("query_string", b"").decode("latin-1")):
                if param == "api_key":
                    supplied = supplied or value
                    break
        return supplied

    @classmethod
    def _session_token(cls, scope) -> str:
        raw = cls._header(scope.get("headers"), "cookie")
        if not raw:
            return ""
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:  # malformed Cookie header: treat as no session
            return ""
        morsel = jar.get(SESSION_COOKIE)
        return morsel.value if morsel else ""

    @classmethod
    def _resolve(cls, scope) -> Principal:
        """Identify the caller. Never raises — a bad credential yields ANONYMOUS."""
        if not settings.auth_enforced:
            return ANONYMOUS
        supplied = cls._supplied_secret(scope)
        if supplied:
            expected = settings.api_key
            if expected and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
                return STATIC_KEY
            user = auth.store().resolve_api_key(supplied)
            if user is not None:
                return Principal(user["user_id"], user["username"], user["is_admin"], "api_key")
        token = cls._session_token(scope)
        if token:
            user = auth.store().resolve_session(token)
            if user is not None:
                return Principal(user["user_id"], user["username"], user["is_admin"], "session")
        return ANONYMOUS

    @staticmethod
    def _csrf_ok(scope) -> bool:
        """Same-origin check for cookie-authenticated mutating requests.

        Browsers always send ``Origin`` on cross-origin and same-origin POST requests, so
        a cookie+POST without one is either a non-browser client (which should use an API
        key) or an attempt to bypass CSRF protection.
        """
        origin = AuthMiddleware._header(scope.get("headers"), "origin")
        host = AuthMiddleware._header(scope.get("headers"), "host")
        if not origin or not host:
            return False
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        return bool(parsed.netloc) and parsed.netloc.lower() == host.lower()

    @staticmethod
    async def _reject(scope, receive, send, detail: str, status: int = 401, code: int = 1008):
        client = scope.get("client") or ("unknown", 0)
        LOGGER.warning(
            "Authentication rejected: %s %s from %s (%s)",
            scope.get("method", "websocket"),
            scope.get("path", ""),
            client[0],
            detail,
        )
        if scope["type"] == "http":
            request_id = (scope.get("state") or {}).get("request_id")
            response = JSONResponse(
                status_code=status,
                content={
                    "detail": detail,
                    "status": status,
                    "error": ERROR_CODES.get(status, "error"),
                    "request_id": request_id,
                },
                headers={"WWW-Authenticate": 'Cookie, ApiKey realm="hesurrogate"'},
            )
            await response(scope, receive, send)
        else:
            await send({"type": "websocket.close", "code": code})

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        principal = self._resolve(scope)
        scope.setdefault("state", {})["principal"] = principal
        token = auth.CURRENT_PRINCIPAL.set(principal)
        try:
            if not settings.auth_enforced:
                await self.app(scope, receive, send)
                return

            is_api = path.startswith("/api")
            is_schema = path in self.PROTECTED_SCHEMA_PATHS
            if not is_api and not is_schema:
                # Static SPA assets: public so the login form can render. The UI shows
                # nothing without a session because /api is gated.
                await self.app(scope, receive, send)
                return
            if scope["type"] == "http" and path in ANONYMOUS_API_PATHS:
                await self.app(scope, receive, send)
                return
            if not principal.authenticated:
                await self._reject(scope, receive, send, "Authentication required")
                return
            if (
                principal.source == "session"
                and scope["type"] == "http"
                and scope.get("method", "GET").upper() in self.MUTATING_METHODS
                and not self._csrf_ok(scope)
            ):
                await self._reject(
                    scope, receive, send, "Cross-origin session request refused", status=403
                )
                return
            await self.app(scope, receive, send)
        finally:
            auth.CURRENT_PRINCIPAL.reset(token)


class RequestContextMiddleware:
    """Attach a ``request_id`` to every HTTP request and echo it in ``X-Request-ID``.

    A caller-supplied ``X-Request-ID`` is honoured so a trace can span the client and the
    API; otherwise a fresh uuid4 hex is generated. The id is stored in ``scope["state"]``
    (so ``request.state.request_id`` works inside handlers) and added to the response,
    including error responses the auth middleware produces further inside.
    """

    HEADER = b"x-request-id"

    def __init__(self, app):
        self.app = app

    @classmethod
    def _incoming(cls, scope) -> str | None:
        for key, value in scope.get("headers") or []:
            if key.lower() == cls.HEADER:
                text = value.decode("latin-1").strip()
                return text or None
        return None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = self._incoming(scope) or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                headers = [
                    (key, value)
                    for key, value in message.get("headers") or []
                    if key.lower() != self.HEADER
                ]
                headers.append((self.HEADER, request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_id)


def _envelope(
    request: Request, status: int, detail: Any, *, headers: dict[str, str] | None = None
) -> JSONResponse:
    """One error shape for every failure the API produces on purpose."""
    body: dict[str, Any] = {
        "detail": detail,
        "status": status,
        "error": ERROR_CODES.get(status, "error"),
        "request_id": getattr(request.state, "request_id", None),
    }
    return JSONResponse(status_code=status, content=body, headers=headers)


def create_app(
    *,
    state_dir: str | Path | None = None,
    registry_root: str | Path | None = None,
    runtime_root: str | Path | None = None,
    mount_runtime: bool = True,
    webui_dir: str | Path | None = None,
    webui_dist: str | Path | None = None,
) -> FastAPI:
    """Build the control-plane app.

    Args:
        state_dir: Where the dashboard's ``experiments.jsonl`` lives. Defaults to
            ``$HESURROGATE_STATE_DIR`` or the API home (``$HESURROGATE_API_HOME``).
        registry_root: Registry whose bundles the dashboard lists and whose circuits the
            mounted runtime serves. Defaults to ``$HESURROGATE_REGISTRY_ROOT`` or the API
            home's ``registry/``; without a directory the registry panel is empty and says
            why.
        runtime_root: Root for the mounted FHE runtime (defaults to ``registry_root``).
        mount_runtime: Mount ``/runtime`` when a registry root is available.
        webui_dir: Path to a single ``index.html`` file served at ``/`` (defaults to the
            built SPA in ``webui/dist``, else the legacy dashboard in ``webui/legacy/``).
        webui_dist: Directory holding the Vite production build (defaults to
            ``webui/dist`` in the repository).
    """
    _check_auth_settings()

    state = Path(state_dir or os.environ.get("HESURROGATE_STATE_DIR") or settings.root)
    registry = registry_root or os.environ.get("HESURROGATE_REGISTRY_ROOT") or settings.registry_dir
    runtime_mounted = bool(mount_runtime and registry and Path(registry).is_dir())

    app = FastAPI(
        title="HESurrogate API",
        version=__version__,
        description=(
            "Plaintext search and simulation control plane, plus the zero-trust encrypted "
            "serving plane. Inference routes accept ciphertexts and public evaluation "
            "keys only — they never accept, log or store a feature row."
        ),
    )
    app.state.store = ExperimentStore(Path(state) / "experiments.jsonl")
    app.state.state_dir = Path(state)
    app.state.registry_root = None if registry is None else str(registry)
    app.state.runtime_mounted = runtime_mounted

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        """Wrap every deliberate HTTP error in the envelope (headers are preserved)."""
        return _envelope(request, exc.status_code, exc.detail, headers=dict(exc.headers or {}))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        """422 with the machine-readable field errors, not a bare string."""
        return _envelope(
            request,
            422,
            [
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in exc.errors()
            ],
        )

    @app.exception_handler(UnsafeName)
    async def _unsafe_name(request: Request, exc: UnsafeName):
        """A caller-supplied path segment that would escape storage is a 400."""
        return _envelope(request, 400, str(exc))

    # Middleware added first ends up innermost. CORS is added last so it stays outermost
    # and can decorate a 401 with CORS headers; the request id wraps the auth rejection so
    # even that response carries X-Request-ID.
    app.add_middleware(AuthMiddleware)
    app.add_middleware(ratelimit.RateLimitMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
        # Session cookies must ride along when the UI is served from another origin;
        # same-origin calls need nothing special.
        allow_credentials=True,
    )

    app.include_router(health_router.router)
    app.include_router(auth_router.router)
    app.include_router(datasets_router.router)
    app.include_router(sensitivity_router.router)
    app.include_router(design_router.router)
    app.include_router(experiments_router.router)
    app.include_router(compilation_router.router)
    app.include_router(bundles_router.router)
    app.include_router(evaluation_router.router)
    app.include_router(explain_router.router)
    app.include_router(federation_router.router)
    app.include_router(reports_router.router)
    app.include_router(gates_router.router)
    app.include_router(registry_router.router)
    app.include_router(keys_router.router)
    app.include_router(inference_router.router)
    app.include_router(projects_router.router)
    app.include_router(jobs_router.router)
    app.include_router(logs_router.router)
    app.include_router(tasks_router.router)
    app.include_router(legacy.router)

    # Capture core + control-plane log records into the per-job store. The handler only
    # forwards records while a job is bound to the current context, so API request
    # handling is not captured.
    log_capture.install()

    # Pin BLAS/OpenMP to the configured budget before the first request: jobs re-apply it
    # at start, but request-path work (inference, evaluation) shares this process and must
    # not oversubscribe either.
    compute.apply_limits()

    # Jobs live in this process, so anything persisted as queued/running at start-up
    # belongs to a previous process that died: mark it interrupted instead of advertising
    # work that no thread is doing.
    job_manager.reconcile()

    if runtime_mounted:
        from hesurrogate.runtime.server.app import create_app as create_runtime

        app.mount("/runtime", create_runtime(runtime_root or registry))

    # Hybrid bundles are a *second runtime* (concrete drives its own protocol at the app
    # root: /list_shapes, /get_client, /add_key, /compute), so each one is mounted rather
    # than re-implemented. The mount prefix is the model name, which is exactly what the
    # plan's /api/hybrid/{model_name}/... paths expect.
    hybrid_root = Path(os.environ.get("HESURROGATE_HYBRID_ROOT") or settings.root / "hybrid")
    if hybrid_root.is_dir():
        from hesurrogate.runtime.server.hybrid import create_hybrid_app

        for bundle in sorted(hybrid_root.glob("*.hybridbundle")):
            name = bundle.name[: -len(".hybridbundle")]
            app.mount(
                f"/api/hybrid/{name}",
                create_hybrid_app(
                    bundle, key_root=settings.keys_dir / "hybrid" / name
                ),
            )

    # Registered last: the SPA catch-all (or legacy ``/``) must never shadow an /api route.
    from .webui import register_webui

    app.state.webui_mode = register_webui(app, webui_dir=webui_dir, webui_dist=webui_dist)

    return app


#: The Phase-6 name for the same factory; kept so existing launches keep working.
create_control_plane = create_app
