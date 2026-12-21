"""MCP tools for HESurrogate (Phase 6.3).

Exposes three development-time operations to an MCP client:

* ``hesurrogate_search`` — run an FHE-aware search and return its leaderboard row;
* ``hesurrogate_fidelity`` — load a bundle, recompile on this host, and report how far
  the simulated circuit moved from the float model;
* ``hesurrogate_compile_status`` — checksum verdict and circuit counters for a registered
  bundle (fail-closed, same gate the registry applies);
* ``hesurrogate_policy`` — the server-side workflows refused by design.

None of these is a serving path: they run in plaintext on the operator's machine.
``mcp>=2`` is an optional extra; importing this module without it raises a message that
names the extra.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ModuleNotFoundError as error:  # pragma: no cover - optional extra
    raise ImportError(
        "the HESurrogate MCP server needs the mcp SDK. Install the extra with "
        "`pip install 'hesurrogate[mcp]'` (mcp>=2)."
    ) from error

from hesurrogate import __version__
from hesurrogate.bundle.he_bundle import verify_he_bundle
from hesurrogate.control.experiments import ExperimentSpec, run_experiment
from hesurrogate.control.fidelity import fidelity_from_bundle
from hesurrogate.control.worker import run_in_subprocess
from hesurrogate.runtime.server import RuntimePool
from hesurrogate.runtime.server.policy import policy_payload

__all__ = ["create_server", "server"]

server = MCPServer(
    name="hesurrogate",
    instructions=(
        "HESurrogate: surrogate search and diagnostics for Concrete ML FHE models. "
        "All tools are plaintext/development-time; none of them performs encrypted "
        "inference (that is the runtime server's job) and none of them returns a claim "
        "that a number came from encryption."
    ),
    version=__version__,
)


def _read_dataset(path: str, target: str) -> tuple[Any, Any]:
    import pandas as pd

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"dataset not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    if target not in frame.columns:
        raise ValueError(f"target column {target!r} is not in {list(frame.columns)}")
    features = frame.drop(columns=[target]).to_numpy(dtype=float)
    labels = frame[target].to_numpy()
    return features, labels


@server.tool()
def hesurrogate_search(
    dataset_csv: str,
    target: str = "target",
    estimator: str = "LogisticRegression",
    n_bits_min: int = 2,
    n_bits_max: int = 6,
    max_iter: int = 4,
    cv: int = 3,
    random_state: int = 0,
) -> dict[str, Any]:
    """Run an FHE-aware surrogate search over ``n_bits`` and return its leaderboard row.

    Args:
        dataset_csv: Path to a CSV with a target column.
        target: Name of the target column.
        estimator: A Concrete ML estimator name from the FHE catalogue.
        n_bits_min, n_bits_max: Inclusive quantisation range searched.
        max_iter: Search budget (bounded by the control-plane limits).
        cv: Cross-validation folds.
        random_state: Seed for the search.

    Returns:
        The experiment row: spec, leaderboard (with ``mode``) and the FHE audit block.
    """
    features, labels = _read_dataset(dataset_csv, target)
    spec = ExperimentSpec.from_payload(
        {
            "estimator": estimator,
            "n_bits_min": n_bits_min,
            "n_bits_max": n_bits_max,
            "max_iter": max_iter,
            "cv": cv,
            "random_state": random_state,
        }
    )
    # A process hop, not a thread: concrete's tracer is thread-local to the main thread.
    return run_in_subprocess(run_experiment, features, labels, spec)


@server.tool()
def hesurrogate_fidelity(
    bundle_path: str,
    dataset_csv: str,
    target: str = "target",
) -> dict[str, Any]:
    """Compare a bundle's float model with its simulated circuit on a CSV dataset.

    The bundle is recompiled on this host (a ``.hebundle`` stores the fitted quantised
    model plus ``server.zip``; only the latter is architecture-specific), so the report
    describes a circuit this machine can actually run.

    Args:
        bundle_path: Directory of a ``.hebundle``.
        dataset_csv: CSV with the same feature columns the bundle was fitted on.
        target: Target column name.

    Returns:
        The fidelity report as a dict, with its reference representation and limitations.
    """
    features, labels = _read_dataset(dataset_csv, target)
    return run_in_subprocess(
        fidelity_from_bundle, str(bundle_path), features, labels
    )


@server.tool()
def hesurrogate_compile_status(
    registry_root: str,
    task_name: str,
    model_version: str = "latest",
) -> dict[str, Any]:
    """Checksum verdict, target hardware and circuit counters for a registered bundle.

    Args:
        registry_root: Registry directory (``<task>/<version>.hebundle``).
        task_name: Task to look up.
        model_version: Version string or ``"latest"``.

    Returns:
        ``{verified, path, target, artifacts, circuit}``; raises when a checksum or the
        architecture gate fails.
    """
    pool = RuntimePool(registry_root)
    server_side = pool.server(task_name, model_version)
    verdict = verify_he_bundle(server_side.bundle_dir)
    metadata = server_side.metadata()
    return {
        "verified": verdict["verified"],
        "path": verdict["path"],
        "target": verdict["target"],
        "artifacts": verdict["artifacts"],
        "circuit": {
            "max_integer_bit_width": metadata["max_integer_bit_width"],
            "programmable_bootstrap_count": metadata["programmable_bootstrap_count"],
            "n_bits": metadata["n_bits"],
        },
        "task_name": metadata["task_name"],
        "model_version": metadata["model_version"],
    }


@server.tool()
def hesurrogate_policy() -> dict[str, Any]:
    """Server-side workflows HESurrogate refuses to run, and where they live instead."""
    return policy_payload(runtime="mcp")


def create_server() -> MCPServer:
    """Return the configured server (the module-level ``server`` is the usual entry)."""
    return server


def main() -> None:
    """Run over stdio (the default MCP transport)."""
    server.run()


if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()


def _dumps(payload: Any) -> str:  # pragma: no cover - debugging aid
    return json.dumps(payload, indent=2, default=str)
