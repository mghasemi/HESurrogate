"""Server FHE Runtime (Phase 6.2).

Stateless wrapper around Concrete ML's ``FHEModelServer``. It never receives plaintext
features: only serialized ciphertexts and evaluation keys cross this boundary.

Importing this package does not import FastAPI or the FHE backend — the HTTP host lives
in :mod:`hesurrogate.runtime.server.app`, and the circuit is loaded on first use.
"""

from hesurrogate.runtime.server.policy import (
    EXCLUDED_SERVER_WORKFLOWS,
    excluded_workflows,
)
from hesurrogate.runtime.server.server import (
    HEModelServer,
    ModelNotFound,
    RuntimePool,
    TargetMismatchError,
    apply_thread_environment,
    check_target,
    host_summary,
)

__all__ = [
    "EXCLUDED_SERVER_WORKFLOWS",
    "HEModelServer",
    "ModelNotFound",
    "RuntimePool",
    "TargetMismatchError",
    "apply_thread_environment",
    "check_target",
    "excluded_workflows",
    "host_summary",
]
