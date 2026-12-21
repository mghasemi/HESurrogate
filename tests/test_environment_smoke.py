"""Tier-1 smoke tests: interpreter, pinned FHE stack, and the FHE boundary.

These are the executable form of the Phase 0 acceptance criteria
(``hesurrogate_implementation_plan.md`` §2 Phase 0):

* the package imports **without** importing the FHE backend at import time
  (lazy loading — manifest/registry tooling must run anywhere);
* the pinned Concrete / Concrete ML stack is importable and reports the versions
  recorded in ``requirements-core.txt``;
* a Concrete ML estimator fits in plaintext, compiles, and predicts in
  **simulation mode** (``fhe="simulate"``);
* the circuit profiler surface used by Phase 2.4 is real: the traced op-graph
  exposes a maximum integer bit-width and a PBS error probability.

Verified API facts that drive the design (concrete-ml 1.9.0 / concrete-python 2.10.0):

* ``fhe="simulate"`` replays the **compiled** circuit's simulator
  (``self.fhe_circuit.simulate`` in ``concrete/ml/sklearn/base.py``). It raises
  ``AttributeError: ... model is not compiled`` unless ``compile(X)`` has run
  first. The implementation plan's "simulate without compiling" wording is
  therefore inaccurate: *simulate needs a compiled circuit*, it just does not need
  a **large** one. Compiling a 4-feature logistic regression costs ~0.05 s, so
  Tier 1 may compile small models; only large/expensive compilations are gated.
* ``circuit.graph.maximum_integer_bit_width()`` is a *method* (not a property) and
  is the profiler primitive behind the bit-width constraint check of Phase 2.3/2.4.
* ``circuit.p_error`` exposes the PBS error probability chosen at compile time.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest


def _toy_classification(n: int = 30, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated 4-feature Gaussian blobs → trivially separable problem."""
    rng = np.random.default_rng(seed)
    X = np.vstack(
        [rng.normal(0.0, 1.0, size=(n, 4)), rng.normal(3.0, 1.0, size=(n, 4))]
    )
    y = np.array([0] * n + [1] * n)
    return X, y


def test_package_import_does_not_load_fhe_backend():
    """`import hesurrogate` must not import `concrete` or `torch` (lazy contract)."""
    code = (
        "import sys, hesurrogate;"
        "assert hesurrogate.__version__;"
        "bad=[m for m in sys.modules if m=='concrete' or m.startswith('concrete.')"
        " or m=='torch' or m.startswith('torch.')];"
        "print(','.join(sorted(bad)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    loaded = [m for m in out.stdout.strip().split(",") if m]
    assert loaded == [], f"importing hesurrogate pulled the FHE/torch stack: {loaded}"


def test_explain_package_import_pulls_no_optional_backend():
    """Phase 5 diagnostics import SALib/matplotlib lazily and never import the FHE stack."""
    code = (
        "import sys, hesurrogate.explain;"
        "bad=[m for m in sys.modules if m=='concrete' or m.startswith('concrete.')"
        " or m=='torch' or m.startswith('torch.') or m=='SALib'"
        " or m.startswith('SALib.') or m=='matplotlib' or m.startswith('matplotlib.')];"
        "print(','.join(sorted(bad)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    loaded = [m for m in out.stdout.strip().split(",") if m]
    assert loaded == [], f"importing hesurrogate.explain pulled optional backends: {loaded}"


def test_serving_packages_import_without_optional_backends():
    """Phase 6 library modules stay importable without fastapi/mcp, and never pull FHE."""
    code = (
        "import sys, hesurrogate.runtime, hesurrogate.runtime.client,"
        " hesurrogate.runtime.server, hesurrogate.control;"
        "bad=[m for m in sys.modules if m=='concrete' or m.startswith('concrete.')"
        " or m=='torch' or m.startswith('torch.') or m=='fastapi'"
        " or m.startswith('fastapi.') or m=='mcp' or m.startswith('mcp.')];"
        "print(','.join(sorted(bad)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    loaded = [m for m in out.stdout.strip().split(",") if m]
    assert loaded == [], f"importing the serving packages pulled optional backends: {loaded}"


def test_pinned_fhe_stack_versions():
    """The installed FHE stack matches the pins in requirements-core.txt."""
    from importlib.metadata import version

    import concrete.ml  # noqa: F401  (import proves the backend loads)
    import pandas
    import sklearn
    from concrete.ml.version import __version__ as cml_version

    # `concrete` (the concrete-python module) exposes no __version__ attribute;
    # the distribution metadata is the only reliable source.
    assert version("concrete-python") == "2.10.0", version("concrete-python")
    assert cml_version == "1.9.0", f"concrete-ml {cml_version} != pinned 1.9.0"
    assert np.__version__ == "1.26.4", f"numpy {np.__version__} != pinned 1.26.4"
    assert sklearn.__version__ == "1.5.0", f"scikit-learn {sklearn.__version__} != 1.5.0"
    assert pandas.__version__ == "2.0.3", f"pandas {pandas.__version__} != 2.0.3"


def test_fit_compile_and_simulate():
    """Plaintext fit → compile → simulated inference, the Phase 2 CV loop.

    Note the order: simulation requires a compiled circuit in Concrete ML 1.9, so
    the candidate flow is fit → compile(X_calibration) → predict(fhe="simulate").
    """
    from concrete.ml.sklearn import LogisticRegression

    X, y = _toy_classification()
    model = LogisticRegression(n_bits=4, max_iter=200)
    model.fit(X, y)

    y_clear = model.predict(X)  # in the clear: the QUANTISED graph, FHE disabled
    model.compile(X)  # tiny model: milliseconds; simulation needs a compiled circuit
    y_sim = model.predict(X, fhe="simulate")  # compiled-circuit simulation

    assert y_clear.shape == y.shape == y_sim.shape
    assert set(np.unique(y_sim)) <= {0, 1}
    # A trivially separable problem must survive 4-bit quantisation.
    assert (y_sim == y).mean() >= 0.95, (y_sim == y).mean()
    # `fhe="disable"` executes the same quantised graph without FHE, so it matches
    # simulation bit-for-bit on circuits without PBS noise. The *unquantised* model is
    # `model.sklearn_model`, which can disagree — Phase 5 measures that gap.
    assert (y_sim == y_clear).mean() == 1.0


def test_circuit_profiler_surface():
    """Phase 2.4's profiler primitives exist and are populated after compile."""
    from concrete.ml.sklearn import LogisticRegression

    X, y = _toy_classification()
    model = LogisticRegression(n_bits=4, max_iter=200).fit(X, y)
    circuit = model.compile(X)

    max_bits = circuit.graph.maximum_integer_bit_width()
    assert isinstance(max_bits, int) and max_bits > 0
    assert 0.0 < circuit.p_error < 1.0

    # The configuration knobs that become Phase 2.1 search parameters.
    from concrete.fhe import Configuration

    cfg = Configuration()
    for field in ("p_error", "global_p_error", "use_gpu", "security_level"):
        assert hasattr(cfg, field), f"Configuration lost the {field!r} knob"


@pytest.mark.fhe_execute
def test_simulate_matches_encrypted_execution():
    """Tier 2: keygen + `fhe="execute"` must reproduce simulation bit-exactly.

    Rows are drawn from *both* classes on purpose: a batch that predicts a single
    constant class would pass this test while proving nothing.
    """
    from concrete.ml.sklearn import LogisticRegression

    X, y = _toy_classification()
    model = LogisticRegression(n_bits=4, max_iter=200).fit(X, y)
    circuit = model.compile(X)

    rows = np.vstack([X[0], X[5], X[-1], X[-5]])  # 2 positives + 2 negatives
    y_clear = model.predict(rows)
    y_sim = model.predict(rows, fhe="simulate")

    circuit.keygen()
    y_fhe = model.predict(rows, fhe="execute")

    assert len(set(y_sim.tolist())) == 2, "test batch is single-class — it proves nothing"
    assert np.array_equal(y_sim, y_fhe), f"simulate={y_sim} execute={y_fhe}"
    # `y_clear` is the same quantised graph without FHE, so encrypted execution must
    # reproduce it exactly; the *float* model (model.sklearn_model) is a different
    # claim and is not asserted here.
    assert np.array_equal(y_clear, y_fhe), f"clear={y_clear} execute={y_fhe}"
