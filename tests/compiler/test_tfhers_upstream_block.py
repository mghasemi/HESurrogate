"""Pin the TFHE-rs upstream block with a measured failure (plan §2 Phase 7.2).

``concrete.fhe.tfhers`` ships in ``concrete-python`` 2.10.0, so "not available" would be
the wrong claim. The true claim is narrower and worse: a radix ciphertext cannot be
imported into a compiled module, because concrete-cpu panics with ``the size limit has been
reached`` (the compiled circuit's input LWE dimension and the radix keyset parameters
disagree). That panic aborts the interpreter, so the probe runs in a **subprocess**: a test
that called it in-process would kill the pytest session.

When this test starts failing on the ``rc != 0`` assertion, the block has lifted upstream —
re-measure ``hesurrogate.adapters.tfhers`` before relaxing the refusal.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.fhe_compile, pytest.mark.experimental]

PROBE = Path(__file__).with_name("_tfhers_import_probe.py")


def test_radix_ciphertext_import_aborts_on_the_pinned_stack():
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    completed = subprocess.run(
        [sys.executable, "-u", str(PROBE)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    output = completed.stdout + completed.stderr
    # The probe must get far enough to prove the *import* is what fails, not compilation
    # or key generation (both of which work on this stack).
    assert "keys ok" in output, f"probe never reached the import step:\n{output[-2000:]}"
    assert "importing a" in output, output[-2000:]
    assert completed.returncode != 0, (
        "the radix import succeeded — the upstream block described in "
        "hesurrogate.adapters.tfhers has lifted. Re-measure predict(fhe='execute') and "
        "simulation before changing the refusal.\n" + output[-2000:]
    )
    assert "the size limit has been reached" in output, output[-2000:]
