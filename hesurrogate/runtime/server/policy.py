"""What the FHE server runtime deliberately does **not** offer.

These are the plan's §2 Phase 6.4 exclusions. They are not missing features waiting to be
built: each one would either put plaintext on the server or run a workflow FHE cannot
support at serving time. Recording them here — instead of leaving their absence
unexplained — means a reader can tell "not implemented" from "refused by design", and a
test asserts that no route is named after one of them.

The client-side SDK is where the relocations live: schema validation, drift logging and
fairness auditing are hooks on :class:`hesurrogate.runtime.client.HEModelClient`, because
that is the only side that sees plaintext.
"""

from __future__ import annotations

from typing import Any

__all__ = ["EXCLUDED_SERVER_WORKFLOWS", "excluded_workflows"]

#: Workflow name -> why it cannot live on the FHE server.
EXCLUDED_SERVER_WORKFLOWS: dict[str, str] = {
    "monitoring": (
        "live drift monitoring reads plaintext traffic; the server only sees ciphertexts. "
        "Input drift is logged client-side, before encryption (client SDK hooks)."
    ),
    "explain_row": (
        "row-level explanations (permutation importance, PDP, ALE) evaluate the model on "
        "plaintext features and belong to the client / development side (Phase 5)."
    ),
    "retraining": (
        "training is plaintext by construction. A server-side RetrainingJob would need the "
        "features next to the circuit, which is exactly what the split forbids; retraining "
        "runs in the optimisation plane and ships a new bundle."
    ),
    "ensembling": (
        "heterogeneous stacking and mixed voting need plaintext model outputs and a "
        "post-processing step; under the split the only ensemble allowed is one that is "
        "compiled into the single terminal circuit (e.g. a random forest)."
    ),
    "serve_forecast": (
        "recursive encrypted forecasting multiplies PBS latency per horizon step and "
        "accumulates rounding error that no per-step gate can see; forecasts are produced "
        "by repeated client requests, each independently verifiable."
    ),
}


def excluded_workflows() -> list[dict[str, str]]:
    """The exclusions as a JSON-safe list, for ``GET /api/policy``."""
    return [
        {"workflow": name, "reason": reason, "side": "client/optimisation"}
        for name, reason in sorted(EXCLUDED_SERVER_WORKFLOWS.items())
    ]


def assert_route_allowed(path: str) -> None:
    """Raise if a route path is named after an excluded server workflow.

    Args:
        path: An HTTP route path such as ``"/api/monitoring"``.

    Raises:
        ValueError: When the path contains an excluded workflow name.
    """
    lowered = path.lower()
    hits: list[str] = [name for name in EXCLUDED_SERVER_WORKFLOWS if f"/{name}" in lowered]
    if hits:
        raise ValueError(
            f"route {path!r} is an excluded server-side workflow ({', '.join(hits)}); see "
            "hesurrogate.runtime.server.policy"
        )


def policy_payload(**extra: Any) -> dict[str, Any]:
    """The ``GET /api/policy`` body."""
    return {
        "excluded_server_workflows": excluded_workflows(),
        "relocated_to": {
            "monitoring": "client SDK hooks (on_request / on_response)",
            "explain_row": "hesurrogate.explain (client side, fhe=\"simulate\")",
            "retraining": "optimisation plane (FHESurrogateSearch) + new bundle",
            "ensembling": "a single compiled circuit, or not at all",
            "serve_forecast": "repeated client requests, one per horizon step",
        },
        **extra,
    }
