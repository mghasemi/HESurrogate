"""Fidelity of a stored bundle, recompiled on this host (control-plane / MCP helper).

A ``.hebundle`` keeps the fitted quantised model and the architecture-specific
``server.zip``; it cannot be used for ``fhe="simulate"`` without recompiling on this
machine. Recompilation is cheap but **thread-sensitive** (see
:mod:`hesurrogate.control.worker`), so callers run this through
:func:`run_in_subprocess` when they are not on a process's main thread.

Boundary: everything here is plaintext/development-time. The report's FHE column is
``fhe="simulate"`` and says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.bundle.he_bundle import load_he_bundle
from hesurrogate.explain.fidelity import fhe_fidelity_report

__all__ = ["fidelity_from_bundle"]


def fidelity_from_bundle(
    bundle_path: str | Path,
    features: Any,
    labels: Any,
) -> dict[str, Any]:
    """Recompile a bundle on this host and report float-vs-simulated fidelity.

    Args:
        bundle_path: ``.hebundle`` directory (checksum-verified on load).
        features: Raw client-side features.
        labels: Targets for the same rows.

    Returns:
        The fidelity report as a JSON-safe dict plus a ``scope`` note explaining that the
        circuit was recompiled here and that the report rows are also the calibration
        inputset.

    Raises:
        HEBundleState: When recompilation fails on this host.
    """
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels)
    bundle = load_he_bundle(bundle_path, verify=True)
    recompiled = bundle.recompile(X)
    report = fhe_fidelity_report(recompiled.pipeline, X, y)
    payload = report.to_dict()
    payload["scope"] = (
        "recompiled on this host from the stored quantised model; the same rows are the "
        "calibration inputset and the reported reference set — point the bundle at "
        "held-out data for a deployment-grade number"
    )
    return payload
