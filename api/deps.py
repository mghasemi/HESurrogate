"""Shared FastAPI dependencies and error-mapping helpers.

A route module imports from here instead of touching storage directly: the identity
(:func:`current_principal`), the ownership gates (:func:`task_access`,
:func:`project_access`, :func:`job_access`), the error constructors, and
:func:`resolve_bundle`, which is the only sanctioned way to load an ``.hebundle``.
"""

import json

from fastapi import HTTPException, Request

from hesurrogate.bundle.he_bundle import HEBundleIntegrityError, load_he_bundle
from hesurrogate.bundle.registry import BUNDLE_SUFFIX, HEModelRegistry

from . import acl, auth
from .config import settings
from .safety import contained_path, safe_segment


def current_principal() -> auth.Principal:
    """The identity behind the request being handled (see ``AuthMiddleware``)."""
    return auth.CURRENT_PRINCIPAL.get()


def require_user():
    """FastAPI dependency: an authenticated caller, or HTTP 401.

    While authentication is not enforced (no shared key, no
    ``HESURROGATE_REQUIRE_AUTH``) every caller is the anonymous principal and the
    dependency passes it through — the open-API behaviour of v1 is preserved, so
    the auth endpoints themselves stay usable in local single-user mode.
    """

    def dependency() -> auth.Principal:
        principal = auth.CURRENT_PRINCIPAL.get()
        if not principal.authenticated and settings.auth_enforced:
            raise HTTPException(status_code=401, detail="Authentication required")
        return principal

    return dependency


def require_admin():
    """FastAPI dependency: an administrator principal, or 401/403."""

    def dependency() -> auth.Principal:
        principal = auth.CURRENT_PRINCIPAL.get()
        if not settings.auth_enforced:
            return principal
        if not principal.authenticated:
            raise HTTPException(status_code=401, detail="Authentication required")
        if not principal.is_admin:
            raise HTTPException(status_code=403, detail="Administrator privileges required")
        return principal

    return dependency


# --------------------------------------------------------------------------- #
# Ownership/sharing enforcement
# --------------------------------------------------------------------------- #
# Router-level dependencies: every task-scoped router declares
# ``dependencies=[Depends(task_access)]`` once, which covers all of its routes
# (including future ones) instead of a per-endpoint audit. The dependency
# resolves the identifier from the matched path and derives the required role
# from the HTTP method: reads need ``viewer``, anything that mutates state needs
# ``editor``. Sharing, deletion and registry promotion stay in the endpoints
# that own those semantics.

_EDIT_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _minimum_role(request: Request) -> str:
    return "editor" if request.method.upper() in _EDIT_METHODS else "viewer"


def task_access(request: Request) -> None:
    """Require view/edit access to the ``task_name`` in the request path.

    A successful *write* by an authenticated user on a task that has no owner
    yet claims it. That single rule replaces per-endpoint bookkeeping: whichever
    authenticated user first creates data under a task name owns it, and later
    writers need an editor grant.
    """
    task_name = request.path_params.get("task_name")
    if task_name is None:
        return
    minimum = _minimum_role(request)
    acl.require_role(acl.TASK, str(task_name), minimum)
    if minimum == "editor":
        acl.claim(acl.TASK, str(task_name))


def project_access(request: Request) -> None:
    """Require view/edit access to the ``project_id`` in the request path."""
    project_id = request.path_params.get("project_id")
    if project_id is None:
        return
    minimum = _minimum_role(request)
    acl.require_role(acl.PROJECT, str(project_id), minimum)
    if minimum == "editor":
        acl.claim(acl.PROJECT, str(project_id))


def leg_for_job(job_id: str):
    """The task or project a job belongs to, as ``(kind, resource_id)``.

    Jobs are task-scoped by construction (``job_manager.list(task_name)``); the
    project link, when present, is recorded as an artifact *after* the job
    finishes, so the task is the authorization source of truth.
    """

    path = settings.job_record_path(job_id)
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    task_name = record.get("task_name")
    if isinstance(task_name, str) and task_name:
        return (acl.TASK, task_name)
    return None


def job_ws_allowed(job_id: str, minimum: str = "viewer") -> bool:
    """WebSocket-safe job authorization check (no ``Request`` object there)."""
    leg = leg_for_job(job_id)
    if leg is None:
        return True  # unknown job: the handler reports "job not found"
    return acl.has_role(leg[0], leg[1], minimum)


def job_access(request: Request) -> None:
    """Require view/edit access to the task owning the ``job_id`` in the path."""
    job_id = request.path_params.get("job_id")
    if job_id is None:
        return
    leg = leg_for_job(str(job_id))
    if leg is None:
        # Unknown job: let the endpoint answer 404 (no existence leak either way).
        return
    acl.require_role(leg[0], leg[1], _minimum_role(request))


def resolve_bundle(
    task_name,
    *,
    model_version=None,
    alias=None,
    verify=False,
):
    """Load a split FHE bundle from a lifecycle alias or an unregistered directory.

    Both the task name and the model version are caller-supplied path segments: they are
    validated (and the resolved path proven to stay inside the task's bundle directory) so
    a request can never load a bundle from elsewhere on the host.

    Args:
        task_name: Registry task name.
        model_version: Exact version id, or an alias resolved through the registry index.
        alias: Lifecycle alias (``production``/``staging``/...) to resolve instead.
        verify: Verify every artifact checksum while loading (fail-closed).

    Returns:
        The loaded :class:`~hesurrogate.bundle.he_bundle.HEModelBundle`.

    Raises:
        fastapi.HTTPException: 404 when nothing resolves, 409 on an integrity failure.
    """
    task_name = safe_segment(task_name, "task name")
    registry = HEModelRegistry(settings.registry_dir)
    try:
        if alias is not None:
            try:
                return registry.load_version(task_name, alias, verify=verify)
            except KeyError as exc:
                raise not_found(exc_message(exc)) from exc
        if model_version is not None:
            bundle_path = contained_path(
                settings.task_bundles_dir(task_name),
                model_version,
                BUNDLE_SUFFIX,
                field="model version",
            )
            if not bundle_path.exists():
                # Not an unregistered bundle directory — it may be a user-chosen alias
                # of a registered version (or an exact registered version id).
                try:
                    return registry.load_version(task_name, model_version, verify=verify)
                except KeyError as exc:
                    raise not_found(
                        f"No bundle {model_version!r} found for task {task_name!r}"
                    ) from exc
            return load_he_bundle(bundle_path, verify=verify)
    except HEBundleIntegrityError as exc:
        # A tampered, truncated or unverifiable artifact is not a client mistake, but a
        # 500 traceback would hide the remedy. 409 names the failure and the way forward.
        raise HTTPException(
            status_code=409,
            detail=(
                f"{exc} The artifact was not loaded. Re-export the bundle from a trusted "
                "run; a checksum mismatch is always refused."
            ),
        ) from exc
    raise bad_request("Either model_version or alias must be provided")


def bundle_summary(bundle):
    """JSON-safe metadata view of an ``HEModelBundle``; never the pipeline object.

    The numbers in ``metrics`` are stored verbatim and were produced by whichever mode the
    caller used (``clear``, ``simulate`` or ``execute``) — this helper does not re-derive
    or re-label them.
    """
    summary = bundle.to_dict()
    summary["manifest_digest"] = None
    return summary


def finite_or_none(value):
    """JSON-safe scalar: NaN/inf become ``None`` so JSON responses stay valid."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def not_found(message):
    return HTTPException(status_code=404, detail=message)


def exc_message(exc: BaseException) -> str:
    """Plain text of ``exc`` for API error details.

    ``str(KeyError("msg"))`` returns the *repr* of its argument (quoted), which
    leaks stray quotes into 404/400 details — strip them when the payload is a
    single string message.
    """
    if isinstance(exc, KeyError) and len(exc.args) == 1 and isinstance(exc.args[0], str):
        return exc.args[0]
    return str(exc)


def bad_request(message):
    return HTTPException(status_code=400, detail=message)


def unprocessable(message, reason=None):
    """422 Unprocessable Entity; ``reason`` optionally tags the response with a stable
    machine-readable code (``X-Reason`` header) so clients can branch on it without
    parsing the human-facing detail text."""
    headers = {"X-Reason": str(reason)} if reason else None
    return HTTPException(status_code=422, detail=message, headers=headers)
