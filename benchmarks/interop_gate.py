#!/usr/bin/env python
"""CLI reporting the experimental Rust / TFHE-rs interoperability gate.

Run from a checkout (or against an installed library)::

    env -u PYTHONPATH ./.venv/bin/python benchmarks/interop_gate.py

Both interop gates are **experimental** and **non-gating**: their pytest cases carry the
``experimental`` marker, are excluded from the release-gating Tier-1/Tier-2 CI selections
(``-m "not experimental"``), and upstream blockers (TFHE-rs version skew, missing Rust
toolchain) never fail a release. The JSON emitted here is the single machine-readable
status block also embedded in the ``p7_*.json`` benchmark snapshots.

Repo-level CLI: it is not packaged in the wheel and does not import ``concrete`` or
``torch`` (it reads the installed ``concrete-python`` version from package metadata only).
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from hesurrogate.adapters.tfhers import (
    TFHERS_MIN_CONCRETE_VERSION,
    TFHERS_REQUIRED_N_BITS,
    TFHERS_SUPPORTED_ESTIMATORS,
)

__all__ = ["GATE_NAME", "GATE_STATUS", "gate_status", "main"]

GATE_NAME = "interop"
#: Status of the Rust/TFHE-rs interop gates for the v0.1.x line.
GATE_STATUS = "experimental"


def _concrete_python_version() -> str | None:
    try:
        return version("concrete-python")
    except PackageNotFoundError:  # pragma: no cover - environment dependent
        return None


def gate_status() -> dict[str, Any]:
    """JSON-safe status of the experimental Rust/TFHE-rs interop gates."""
    return {
        "gate": GATE_NAME,
        "status": GATE_STATUS,
        "release_gating": False,
        "note": (
            "Experimental interop gates are excluded from release-gating CI "
            "(pytest -m 'not experimental'); upstream blockers do not fail a release."
        ),
        "gates": {
            "rust_export_build": {
                "status": GATE_STATUS,
                "release_gating": False,
                "opt_in_test": "tests/bundle/test_rust_export_build.py",
                "requires": (
                    "cargo with nightly Rust (or RUSTC_BOOTSTRAP=1), OpenSSL headers and "
                    "crates.io/GitHub release access; skipped when cargo is absent"
                ),
            },
            "tfhe_rs_radix": {
                "status": GATE_STATUS,
                "release_gating": False,
                "opt_in_test": "tests/compiler/test_tfhers_upstream_block.py",
                "blocked_upstream": True,
                "min_concrete_version": TFHERS_MIN_CONCRETE_VERSION,
                "required_n_bits": TFHERS_REQUIRED_N_BITS,
                "supported_estimators": list(TFHERS_SUPPORTED_ESTIMATORS),
                "installed_concrete_python": _concrete_python_version(),
                "reason": (
                    "TFHE-rs version skew: concrete-python bundles tfhe 0.10.0 while "
                    "concrete-ml-extensions builds against later TFHE-rs revisions; "
                    "execution returns wrong labels or aborts (see docs/guides/interoperability.md)"
                ),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="interop_gate.py",
        description=(
            "Report the experimental Rust/TFHE-rs interop gate status (non-gating for releases)."
        ),
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="emit single-line JSON instead of an indented payload",
    )
    args = parser.parse_args(argv)
    payload = gate_status()
    print(json.dumps(payload, indent=None if args.compact else 2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
