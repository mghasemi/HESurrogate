"""Consistency tests for the measured Honest FHE Benchmark snapshot (G2.2).

They do not pin timing numbers (those vary per run); they pin the structure, the
protocol hash/version, arithmetic consistency between finalists and summary, and that the
published Markdown reports are regenerated exactly from ``honest_benchmark.json``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPT = ROOT / "benchmarks" / "honest_benchmark_run.py"
PROTOCOL_SCRIPT = ROOT / "benchmarks" / "honest_benchmark.py"
JSON_PATH = ROOT / "benchmarks" / "honest_benchmark.json"
MD_PATH = ROOT / "benchmarks" / "honest_benchmark.md"
DOCS_PATH = ROOT / "docs" / "guides" / "honest-benchmark.md"


def _load(name: str, path: Path):
    here = str(path.parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not JSON_PATH.exists(), reason="benchmark snapshot not generated yet")
def test_snapshot_structure_and_protocol_binding():
    protocol_mod = _load("hesurrogate_honest_benchmark_results", PROTOCOL_SCRIPT)
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert payload["protocol"]["version"] == protocol_mod.PROTOCOL_VERSION == "1.0.1"
    assert payload["protocol"]["sha256"] == protocol_mod.EXPECTED_PROTOCOL_SHA256
    assert [d["name"] for d in payload["datasets"]] == list(protocol_mod.DATASET_NAMES)
    assert payload["run"]["failed_datasets"] == {}
    for dataset in payload["datasets"]:
        assert dataset["task"] == protocol_mod.DATASET_TASKS[dataset["name"]]
        for arm in ("baseline", "hesurrogate"):
            block = dataset[arm]
            assert "families" in block and "selected" in block
            assert "finalist" in block and "execution" in block
            assert block["finalist"]["status"] in {"ok", "failed"}
        assert set(dataset["frontier"]) == {
            "accuracy_vs_latency",
            "accuracy_vs_bit_width",
            "accuracy_vs_bootstraps",
            "accuracy_vs_key_material",
        }


@pytest.mark.skipif(not JSON_PATH.exists(), reason="benchmark snapshot not generated yet")
def test_summary_deltas_match_finalists_and_pooled_stats_recompute():
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    paired = {row["dataset"]: row for row in payload["summary"]["paired"]}
    assert len(paired) == 8
    for dataset in payload["datasets"]:
        name = dataset["name"]
        row = paired[name]
        base = dataset["baseline"]["finalist"]["primary"]["simulate"]
        he = dataset["hesurrogate"]["finalist"]["primary"]["simulate"]
        assert row["baseline"] == base
        assert row["hesurrogate"] == he
        if base is not None and he is not None:
            assert row["delta"] == pytest.approx(he - base)
        else:
            assert row["delta"] is None
    deltas = [row["delta"] for row in paired.values() if row["delta"] is not None]
    pooled = payload["summary"]["pooled"]
    assert pooled["n_scored"] == len(deltas)
    assert pooled["mean_delta"] == pytest.approx(sum(deltas) / len(deltas))
    assert pooled["win_tie_loss"]["wins"] == sum(1 for d in deltas if d > 0)
    assert pooled["win_tie_loss"]["losses"] == sum(1 for d in deltas if d < 0)
    assert pooled["win_tie_loss"]["ties"] == sum(1 for d in deltas if d == 0)
    ci = pooled["bootstrap_ci95"]
    assert len(ci) == 2 and ci[0] <= ci[1]
    assert pooled["h1_superiority"] == (bool(ci[0] > 0) and pooled["n_failures"] == 0)


@pytest.mark.skipif(not JSON_PATH.exists(), reason="benchmark snapshot not generated yet")
def test_reports_are_regenerated_from_json_and_docs_page_is_clean():
    run_mod = _load("hesurrogate_honest_run_results", RUN_SCRIPT)
    payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert MD_PATH.read_text(encoding="utf-8") == run_mod.render_report(payload, nav=False)
    docs_text = DOCS_PATH.read_text(encoding="utf-8")
    assert docs_text == run_mod.render_report(payload, nav=True)
    assert "G2.2" not in docs_text and "Phase" not in docs_text
    assert "https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/DESIGN.md" in docs_text
    # Modes are always labelled.
    assert "fhe=\"simulate\"" in docs_text and "fhe=\"execute\"" in docs_text
