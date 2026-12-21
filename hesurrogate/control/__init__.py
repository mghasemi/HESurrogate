"""Plaintext control-plane logic that the library can own without a web stack.

The experiment runner, the bundle-fidelity helper and the process-hop used for
compilation-bearing work live here: they depend on the search/explain core and nothing
else, so the control plane (`api/`), the MCP server and future job runners share one
implementation while the FastAPI host stays a repo-level application.
"""

from hesurrogate.control.experiments import LIMITS, ExperimentSpec, run_experiment
from hesurrogate.control.fidelity import fidelity_from_bundle
from hesurrogate.control.worker import SubprocessError, run_in_subprocess

__all__ = [
    "LIMITS",
    "ExperimentSpec",
    "SubprocessError",
    "fidelity_from_bundle",
    "run_experiment",
    "run_in_subprocess",
]
