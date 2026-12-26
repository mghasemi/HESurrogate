"""G2.1 pre-registered benchmark protocol tests (benchmarks/DESIGN.md).

Pins the frozen protocol hash, the 8-dataset cohort, the dataset/split fingerprints and the
equal-budget arms. These are fast-tier tests: they load offline scikit-learn datasets only
and never compile a circuit or import concrete/torch.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "honest_benchmark.py"
DESIGN = ROOT / "benchmarks" / "DESIGN.md"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("hesurrogate_honest_benchmark", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protocol_verify_reports_ok():
    module = _load_gate_module()
    report = module.verify_protocol(check_pins=True)
    assert report["ok"] is True, report["errors"]
    assert report["protocol_sha256"] == module.EXPECTED_PROTOCOL_SHA256
    assert report["n_datasets"] == 8


def test_protocol_document_is_deterministic_and_matches_design():
    module = _load_gate_module()
    first = module.protocol_document()
    second = module.protocol_document()
    assert first == second
    text = DESIGN.read_text(encoding="utf-8")
    assert first["protocol_sha256"] in text
    assert "benchmarks/honest_benchmark.py --protocol" in text
    for record in first["protocol"]["datasets"]:
        assert record["name"] in text
        assert record["data_sha256"] in text
        assert record["split_sha256"] in text


def test_dataset_cohort_is_eight_diverse_datasets_with_disjoint_splits():
    module = _load_gate_module()
    protocol = module.protocol_document()["protocol"]
    records = protocol["datasets"]
    names = [record["name"] for record in records]
    assert names == list(module.DATASET_NAMES)
    assert len(names) == 8
    tasks = [record["task"] for record in records]
    assert tasks.count("classification") == 4
    assert tasks.count("regression") == 4
    for record in records:
        assert record["n_train"] + record["n_test"] == record["n_rows"]
        assert record["seeds"]["split"] == module.MASTER_SEED + 10 * module.dataset_index(
            record["name"]
        )
        assert {"primary", "secondary"} <= set(record["metrics"])
        _X, y = module.load_dataset(record["name"])
        train_idx, test_idx = module.split_indices(record["name"], y)
        assert set(train_idx.tolist()).isdisjoint(test_idx.tolist())
        assert sorted(train_idx.tolist() + test_idx.tolist()) == list(range(len(y)))
        assert module.split_fingerprint(record["name"], train_idx, test_idx) == record[
            "split_sha256"
        ]


def test_arms_are_equal_budget_with_only_fhe_scoring_different():
    module = _load_gate_module()
    protocol = module.protocol_document()["protocol"]
    baseline = protocol["arms"]["baseline"]["search"]
    hesurrogate = protocol["arms"]["hesurrogate"]["search"]
    for key in ("folds", "trials", "min_evals", "search_seed", "estimator_random_state"):
        assert baseline[key] == hesurrogate[key]
    assert baseline["scoring"] == "plaintext_primary_metric"
    assert hesurrogate["scoring"] == "fhe_simulate_primary_metric"
    assert baseline["fhe_knobs"] == "none (model hyperparameters only)"
    assert protocol["version"] == "1.0.1"
    assert baseline["trials_per_family"] == hesurrogate["trials_per_family"] == 5
    assert protocol["equal_budget"]["wall_clock_budget"] is None
    assert protocol["equal_budget"]["search_trials_per_dataset_arm"] == 20
    assert protocol["equal_budget"]["cv_folds"] == 3
    assert protocol["arms"]["hesurrogate"]["budget"]["require_compiled"] is True
    assert protocol["arms"]["baseline"]["post_hoc"]["compile_n_bits"] == 4
    for families in protocol["model_families"].values():
        assert len(families) == 4
    assert protocol["execution"]["keygens"] == 2
    assert protocol["execution"]["rows"] == 5
    assert protocol["statistics"]["bootstrap"]["resamples"] == 10000


def test_cli_protocol_and_check_commands():
    module = _load_gate_module()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = module.main(["--protocol", "--compact"])
    assert rc == 0
    doc = json.loads(out.getvalue().strip())
    assert doc["protocol_sha256"] == module.EXPECTED_PROTOCOL_SHA256

    out_check = io.StringIO()
    with contextlib.redirect_stdout(out_check):
        rc_check = module.main(["--check", "--compact"])
    assert rc_check == 0, out_check.getvalue()
    report = json.loads(out_check.getvalue())
    assert report["ok"] is True, report["errors"]
