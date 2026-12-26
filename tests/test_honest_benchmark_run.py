"""Fast tests for the Honest FHE Benchmark measurement helpers (G2.2).

These cover pure functions only: Pareto dominance, bootstrap CI, paired summary and report
rendering from synthetic results. The measured artifacts are pinned by
``tests/test_honest_benchmark_results.py`` (skipped until the snapshot exists).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPT = ROOT / "benchmarks" / "honest_benchmark_run.py"


def _load_module():
    import sys

    here = str(RUN_SCRIPT.parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("hesurrogate_honest_run", RUN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pareto_front_drops_dominated_points_and_keeps_ties():
    module = _load_module()
    points = [
        {"name": "low", "score": 0.7, "cost": 1},
        {"name": "mid", "score": 0.9, "cost": 2},
        {"name": "dominated", "score": 0.85, "cost": 3},
        {"name": "high", "score": 0.95, "cost": 5},
        {"name": "same", "score": 0.7, "cost": 1},
    ]
    front = module._pareto_front(points, "cost")
    names = [p["name"] for p in front]
    assert "dominated" not in names
    assert {"low", "same", "mid", "high"} <= set(names)
    # Sorted by cost ascending.
    assert [p["cost"] for p in front] == sorted(p["cost"] for p in front)


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    module = _load_module()
    values = [0.1, -0.2, 0.25, 0.0, 0.15, -0.05]
    first = module._bootstrap_ci(values, 123)
    second = module._bootstrap_ci(values, 123)
    assert first == second
    assert len(first) == 2
    assert first[0] <= sum(values) / len(values) <= first[1]
    assert module._bootstrap_ci([], 1) is None


def _synthetic_dataset(name, task, baseline, hesurrogate):
    return {
        "name": name,
        "task": task,
        "baseline": {
            "selected": {"family": "Ridge"},
            "finalist": {
                "status": "ok" if baseline is not None else "failed",
                "error": None if baseline is not None else "boom",
                "family": "Ridge",
                "n_bits": 4,
                "primary": {"simulate": baseline},
                "profiles": {"repeat_0": {}},
            },
            "families": {},
            "sweep": [],
            "execution": {"status": "ok", "summary": {"divergence_per_keygen": []}},
        },
        "hesurrogate": {
            "selected": {"family": "DecisionTreeRegressor"},
            "finalist": {
                "status": "ok" if hesurrogate is not None else "failed",
                "error": None if hesurrogate is not None else "boom",
                "family": "DecisionTreeRegressor",
                "n_bits": 6,
                "primary": {"simulate": hesurrogate},
                "profiles": {"repeat_0": {}},
            },
            "families": {},
            "execution": {
                "status": "failed",
                "error": "compile failed",
                "summary": {
                    "divergence_per_keygen": [
                        {
                            "keygen_index": 0,
                            "label_agreement_simulate_vs_execute": 0.8,
                            "max_probability_abs_diff": 0.01,
                        }
                    ]
                },
            },
        },
        "frontier": {},
    }


def test_summarise_computes_paired_statistics_and_failures():
    module = _load_module()
    datasets = [
        _synthetic_dataset("a", "classification", 0.8, 0.9),
        _synthetic_dataset("b", "classification", 0.9, 0.85),
        _synthetic_dataset("c", "regression", 0.5, None),
    ]
    summary = module._summarise(datasets)
    paired = {row["dataset"]: row for row in summary["paired"]}
    assert paired["a"]["delta"] == 0.9 - 0.8
    assert paired["b"]["delta"] < 0
    assert paired["c"]["outcome"] == "hesurrogate_failed"
    pooled = summary["pooled"]
    assert pooled["n_datasets"] == 3
    assert pooled["n_scored"] == 2
    assert pooled["n_failures"] == 1
    assert pooled["win_tie_loss"] == {"wins": 1, "ties": 0, "losses": 1}
    assert pooled["h1_superiority"] is False
    assert summary["divergence"]["classification"][0]["dataset"] == "a"
    assert any(f["stage"] == "finalist" for f in summary["failures"])
    assert any(f["stage"] == "execution" for f in summary["failures"])


def test_dataset_frontier_uses_ok_sweep_and_skips_penalised_trials():
    module = _load_module()
    result = {
        "baseline": {
            "selected": {"family": "Ridge"},
            "sweep": [
                {
                    "n_bits": 2,
                    "status": "ok",
                    "dev_cv_simulate_score": 0.4,
                    "latency_ms_proxy": 1.0,
                    "max_integer_bit_width": 8,
                    "programmable_bootstrap_count": 0,
                    "serialized_key_material_bytes": 0,
                },
                {
                    "n_bits": 4,
                    "status": "failed",
                    "dev_cv_simulate_score": None,
                    "latency_ms_proxy": None,
                    "max_integer_bit_width": None,
                    "programmable_bootstrap_count": None,
                    "serialized_key_material_bytes": None,
                },
            ],
        },
        "hesurrogate": {
            "families": {
                "DecisionTreeRegressor": {
                    "status": "ok",
                    "trials": [
                        {
                            "trial": 0,
                            "cv_score": 0.7,
                            "penalised": False,
                            "fhe_params": {"fhe_n_bits": 4},
                            "latency_ms_proxy": 2.0,
                            "max_integer_bit_width": 10,
                            "programmable_bootstrap_count": 6,
                            "serialized_key_material_bytes": 100,
                        },
                        {
                            "trial": 1,
                            "cv_score": None,
                            "penalised": True,
                            "fhe_params": {"fhe_n_bits": 4},
                            "latency_ms_proxy": 3.0,
                            "max_integer_bit_width": 30,
                            "programmable_bootstrap_count": 999,
                            "serialized_key_material_bytes": 999,
                        },
                    ],
                }
            }
        },
    }
    frontier = module._dataset_frontier(result)
    assert set(frontier) == {label for label, _ in module.FRONTIER_PAIRS}
    latency = frontier["accuracy_vs_latency"]
    assert len(latency["baseline"]) == 1
    assert [p["trial"] for p in latency["hesurrogate"]] == [0]
    assert latency["baseline"][0]["n_bits"] == 2


def test_report_rendering_contains_headline_and_mode_labels():
    module = _load_module()
    datasets = [_synthetic_dataset("a", "classification", 0.8, 0.9)]
    summary = module._summarise(datasets)
    payload = {
        "protocol": {"version": "1.0.1", "sha256": "abc", "frozen": "2026-12-26"},
        "run": {"date": "2026-12-26", "workers": 1, "wall_seconds": 1.0},
        "host": {"platform": "Linux/x86_64", "python": "3.11.15"},
        "datasets": datasets,
        "summary": summary,
    }
    text = module.render_report(payload, nav=True)
    assert "# The Honest FHE Benchmark — measured results" in text
    assert "simulate" in text and "execute" in text
    assert "Negative results and failure modes" in text
    assert "a" in text
    # `_finalist_row` must tolerate minimal synthetic finalists.
    row = module._finalist_row(datasets[0], "baseline")
    assert row["dataset"] == "a"
    assert row["primary_simulate"] == 0.8
