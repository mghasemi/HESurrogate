"""Health, readiness and the policy manifest.

``/api/health`` is the liveness probe: cheap, unauthenticated, and it never imports the
FHE backend (a probe must not pay for ``concrete`` import time, and ``import
hesurrogate`` is contractually free of it).

``/api/ready`` is the readiness probe: it reports the versions a run would actually use,
the hardware a compiled circuit would be built for, whether this host can compile at all
(concrete-python shells out to the system linker), and the storage roots the API needs to
write.

``/api/policy`` publishes the server-side workflows this platform refuses, as data (see
:mod:`hesurrogate.runtime.server.policy`) — an exclusion that exists only in prose is an
exclusion a client will keep trying to use.
"""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
from typing import Any

from fastapi import APIRouter, Request

from hesurrogate import __version__
from hesurrogate.runtime.server.policy import policy_payload

from ..config import settings

router = APIRouter(prefix="/api", tags=["health"])

#: Packages whose version changes what a compiled circuit means.
_TRACKED_PACKAGES = ("concrete-ml", "concrete-python", "scikit-learn", "numpy", "torch")


def _version(name: str) -> str | None:
    """Installed version of ``name`` without importing it (``None`` when absent)."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Liveness. Never touches storage, the FHE backend, or the auth database.

    ``runtime_mounted``/``registry_root``/``state_dir`` are here for the dashboard, which
    needs to know whether its registry panel and client-specs links will work before it
    renders them.
    """
    registry = getattr(request.app.state, "registry_root", None)
    return {
        "status": "ok",
        "version": __version__,
        "state_dir": str(getattr(request.app.state, "state_dir", settings.root)),
        "registry_root": None if registry is None else str(registry),
        "runtime_mounted": bool(getattr(request.app.state, "runtime_mounted", False)),
    }


@router.get("/ready")
def ready() -> dict[str, Any]:
    """Readiness: versions, target hardware, compiler availability, storage.

    ``status`` is ``ready`` when every blocking check passes and ``degraded`` otherwise;
    the ``checks`` map names each condition so a deployment can alert on the one that
    failed rather than on the aggregate.
    """
    from hesurrogate.bundle.he_bundle import target_hardware

    linker = shutil.which("ld")
    checks = {
        "storage_writable": all(
            directory.exists() and directory.is_dir()
            for directory in (settings.datasets_dir, settings.jobs_dir, settings.bundles_dir)
        ),
        "compiler_linker": linker is not None,
        "registry_root": settings.registry_dir.is_dir(),
    }
    return {
        "status": "ready" if all(checks.values()) else "degraded",
        "version": __version__,
        "checks": checks,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "target": target_hardware("cpu"),
            "linker": linker,
            "packages": {name: _version(name) for name in _TRACKED_PACKAGES},
        },
        "storage": {
            "root": str(settings.root),
            "registry": str(settings.registry_dir),
        },
        "auth_enforced": bool(settings.auth_enforced),
        "job": {
            "isolation": settings.job_isolation,
            "timeout_s": settings.job_timeout_seconds,
        },
    }


@router.get("/policy")
def policy() -> dict[str, Any]:
    """Server-side workflows this platform refuses, with where each one moved to.

    The list is data, not documentation: the control plane, the MCP server and the
    dashboard all read it, so a client cannot invent a retraining route and assume it
    exists.
    """
    return policy_payload(
        control_plane="plaintext search + simulation evaluation",
        runtime="mounted at /runtime and /api/inference",
    )
