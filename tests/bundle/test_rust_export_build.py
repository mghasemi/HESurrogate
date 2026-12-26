"""Opt-in build gate for the generated Rust crate (Phase 7.1).

Tier 2 (`fhe_execute`): it builds a generated crate with `cargo` (which re-compiles the
MLIR and needs nightly Rust or ``RUSTC_BOOTSTRAP=1``, OpenSSL headers and crates.io
access) and executes keygen → encrypt → server evaluation → decrypt in Rust, comparing
the decrypted tensor with the Python simulation for the same integer input.

Skipped when no ``cargo`` is on ``PATH``: the default Tier-2 runner (nightly CI, Docker)
does not install Rust. Requirements and the measured run live in
``docs/guides/interoperability.md``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import HEModelBundle
from hesurrogate.core.split import SplitFHEPipeline

pytestmark = [
    pytest.mark.fhe_execute,
    pytest.mark.experimental,
    pytest.mark.skipif(
        shutil.which("cargo") is None,
        reason="no cargo on PATH (Rust build gate is opt-in; see docs/guides/interoperability.md)",
    ),
]


def test_generated_crate_builds_and_matches_simulation(tmp_path):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.0, 1.0, (30, 4)), rng.normal(3.0, 1.0, (30, 4))])
    y = np.array([0] * 30 + [1] * 30)
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator("DecisionTreeClassifier", n_bits=4, max_depth=2, random_state=0),
            ),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    bundle_path = HEModelBundle(pipeline=pipeline, task_name="rust-build", metrics={}).save(
        tmp_path / "bundle.hebundle", rust_export=True
    )
    crate = tmp_path / "crate"
    shutil.copytree(bundle_path / "rust", crate)

    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    build = subprocess.run(
        ["cargo", "build"], cwd=crate, capture_output=True, text=True, env=env, timeout=900
    )
    assert build.returncode == 0, (build.stdout + build.stderr)[-4000:]

    run = subprocess.run(
        [str(crate / "target" / "debug" / "rust-build")],
        cwd=crate,
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    match = re.search(
        r"_lambda__proxy: dims \[([^\]]*)\] values \[([^\]]*)\]", run.stdout
    )
    assert match is not None, run.stdout
    dims = [int(part) for part in match.group(1).split(",")]
    rust_values = [int(part) for part in match.group(2).split(",")]

    circuit = pipeline.fhe_estimator.fhe_circuit
    simulated = np.asarray(circuit.simulate(np.zeros((1, X.shape[1]), dtype=np.int64)))
    assert dims == list(simulated.shape)
    assert rust_values == simulated.ravel().tolist()
