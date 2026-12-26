"""Pin the experimental Rust/TFHE-rs interop gate status (Phase G1.3).

The status block is the single machine-readable record that both interop gates are
``experimental`` and non-gating for releases; the benchmark CLI and the two opt-in tests
carry the same label.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

GATE_SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "interop_gate.py"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("hesurrogate_interop_gate", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_interop_gate_is_marked_experimental_and_non_gating():
    module = _load_gate_module()
    status = module.gate_status()
    assert status["gate"] == "interop"
    assert status["status"] == "experimental"
    assert status["release_gating"] is False
    gates = status["gates"]
    assert set(gates) == {"rust_export_build", "tfhe_rs_radix"}
    for gate in gates.values():
        assert gate["status"] == "experimental"
        assert gate["release_gating"] is False
        assert gate["opt_in_test"].startswith("tests/")
    assert gates["tfhe_rs_radix"]["blocked_upstream"] is True
    assert gates["tfhe_rs_radix"]["required_n_bits"] == 8
    assert "DecisionTreeClassifier" in gates["tfhe_rs_radix"]["supported_estimators"]
    source = GATE_SCRIPT.read_text(encoding="utf-8")
    assert "import concrete" not in source and "import torch" not in source


def test_interop_tests_carry_the_experimental_marker():
    root = GATE_SCRIPT.parents[1]
    for relative in (
        "tests/bundle/test_rust_export_build.py",
        "tests/compiler/test_tfhers_upstream_block.py",
    ):
        text = (root / relative).read_text(encoding="utf-8")
        assert "pytest.mark.experimental" in text, relative
