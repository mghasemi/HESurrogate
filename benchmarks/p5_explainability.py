"""Phase 5 measurement run: what the explainability stage costs and reports.

Run with the project venv (see AGENTS.md):

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p5_explainability.py

Every number written to ``p5_explainability.json`` comes from this run on this host;
the design note quotes the file, never this script's prose.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.explain import (
    accumulated_local_effects,
    build_report,
    fhe_fidelity_report,
    local_explanations,
    nested_cv_score,
    partial_dependence,
    permutation_importance,
    sensitivity_indices,
    split_conformal_prediction_sets,
    split_conformal_regression_interval,
)

HERE = Path(__file__).resolve().parent
SEED = 0


def data(n: int = 60, d: int = 4):
    rng = np.random.default_rng(SEED)
    X = np.vstack([rng.normal(0.0, 1.0, (n, d)), rng.normal(2.0, 1.0, (n, d))])
    y = np.array([0] * n + [1] * n)
    y_reg = 2.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + rng.normal(0.0, 0.2, len(y))
    order = np.random.default_rng(SEED + 1).permutation(len(y))
    return X[order], y[order], y_reg[order]


def timed(label: str, function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 4)


def build(name: str, X, target, **params):
    pipeline = SplitFHEPipeline(
        [("scaler", StandardScaler()), ("estimator", get_fhe_estimator(name, **params))]
    ).fit(X, target)
    started = time.perf_counter()
    pipeline.compile(X)
    return pipeline, round(time.perf_counter() - started, 4)


def classifier_section(X, y) -> dict:
    linear, linear_compile = build("LogisticRegression", X, y, n_bits=4, max_iter=300)
    tree, tree_compile = build(
        "DecisionTreeClassifier", X, y, n_bits=2, max_depth=3, random_state=0
    )
    results: dict = {
        "linear": {"compile_s": linear_compile},
        "tree": {"compile_s": tree_compile},
    }

    for key, pipeline in (("linear", linear), ("tree", tree)):
        fidelity = fhe_fidelity_report(pipeline, X, y)
        results[key].update(
            {
                "reference": fidelity.reference,
                "agreement_float_vs_simulate": fidelity.predictions["agreement"],
                "n_disagreements": fidelity.predictions["n_disagreements"],
                "mean_abs_probability_delta": fidelity.classification[
                    "mean_abs_probability_delta"
                ],
                "ece_reference": fidelity.classification["ece_reference"],
                "ece_simulated": fidelity.classification["ece_simulated"],
                "accuracy_reference": fidelity.classification["accuracy_reference"],
                "accuracy_simulated": fidelity.classification["accuracy_simulated"],
                "max_integer_bit_width": fidelity.fhe["circuit"]["maximum_integer_bit_width"],
                "programmable_bootstrap_count": fidelity.fhe["circuit"][
                    "programmable_bootstrap_count"
                ],
                "circuit_complexity": fidelity.fhe["circuit"]["complexity"],
                "key_sizes_bytes": {
                    name: fidelity.fhe["circuit"]["statistics"].get(name)
                    for name in (
                        "size_of_secret_keys",
                        "size_of_bootstrap_keys",
                        "size_of_keyswitch_keys",
                    )
                },
            }
        )

    small, small_compile = build("LogisticRegression", X, y, n_bits=2, max_iter=300)
    small_fidelity = fhe_fidelity_report(small, X, y)
    results["linear_2bit"] = {
        "compile_s": small_compile,
        "reference": small_fidelity.reference,
        "agreement_float_vs_simulate": small_fidelity.predictions["agreement"],
        "n_disagreements": small_fidelity.predictions["n_disagreements"],
        "accuracy_reference": small_fidelity.classification["accuracy_reference"],
        "accuracy_simulated": small_fidelity.classification["accuracy_simulated"],
        "mean_abs_probability_delta": small_fidelity.classification[
            "mean_abs_probability_delta"
        ],
    }

    importance, importance_s = timed(
        "importance", permutation_importance, tree, X, y, n_repeats=5, random_state=SEED
    )
    results["timings_s"] = {"permutation_importance": importance_s}
    results["importance"] = [
        {"feature": row["feature"], "mean": round(row["importance_mean"], 4)}
        for row in importance.rows[:4]
    ]

    pdp, pdp_s = timed(
        "pdp", partial_dependence, tree, X, 0, grid_resolution=25, kind="both"
    )
    results["timings_s"]["partial_dependence"] = pdp_s
    results["pdp"] = {"feature": pdp.feature, "grid": len(pdp.grid)}

    ale, ale_s = timed("ale", accumulated_local_effects, tree, X, [0, 1, 2, 3], bins=20)
    results["timings_s"]["ale_4_features"] = ale_s
    results["ale"] = {curve.feature: round(max(curve.ale) - min(curve.ale), 4) for curve in ale}

    local, local_s = timed(
        "local", local_explanations, tree, X, rows=[0, 1, 2, 3, 4], n_background=32
    )
    results["timings_s"]["local_5_rows"] = local_s
    results["local_top_feature"] = local[0].contributions[0]["feature"]

    for method in ("sobol", "morris", "delta"):
        result, seconds = timed(
            f"sensitivity_{method}",
            sensitivity_indices,
            tree,
            X,
            method=method,
            n_samples=128,
            num_resamples=8,
            random_state=SEED,
        )
        results["timings_s"][f"sensitivity_{method}"] = seconds
        results.setdefault("sensitivity", {})[method] = {
            "n_evaluations": result.n_evaluations,
            "top": max(
                zip(result.names, result.indices[list(result.indices)[0]], strict=True),
                key=lambda pair: pair[1],
            )[0],
        }

    sets, conformal_s = timed(
        "conformal", split_conformal_prediction_sets, tree, X, y, alpha=0.1
    )
    results["timings_s"]["conformal_sets"] = conformal_s
    results["conformal"] = {
        "alpha": sets.alpha,
        "q_level": round(sets.q_level, 6),
        "empirical_coverage": sets.empirical_coverage,
        "mean_size": sets.mean_size,
    }

    def factory(**params):
        return SplitFHEPipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "estimator",
                    get_fhe_estimator(
                        "LogisticRegression", n_bits=int(params.get("n_bits", 4)), max_iter=100
                    ),
                ),
            ]
        )

    nested, nested_s = timed(
        "nested",
        nested_cv_score,
        factory,
        X,
        y,
        {"n_bits": [3, 4]},
        outer_splits=2,
        inner_splits=2,
        calibration_fraction=0.25,
        min_calibration_rows=16,
        random_state=SEED,
    )
    results["timings_s"]["nested_cv_2x2x2"] = nested_s
    results["nested_cv"] = {
        "mean_score": round(nested.mean_score, 4),
        "std_score": round(nested.std_score, 4),
        "n_compilations": nested.n_compilations,
    }

    report, report_s = timed(
        "report",
        build_report,
        tree,
        X,
        y,
        sensitivity="sobol",
        sensitivity_samples=64,
        conformal=True,
        local_rows=2,
    )
    results["timings_s"]["build_report"] = report_s
    results["report"] = {
        "markdown_chars": len(report.to_markdown()),
        "counts": report.counts,
    }

    workspace = Path(tempfile.mkdtemp(prefix="p5-report-"))
    try:
        saved, save_s = timed("save", report.save, workspace, pdf=True)
        results["timings_s"]["save_with_pdf"] = save_s
        results["report"]["pdf_bytes"] = (workspace / "report.pdf").stat().st_size
        results["report"]["artifacts"] = sorted(
            Path(path).name for path in saved.values()
        )
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    return results


def regression_section(X, y_reg) -> dict:
    ridge, compile_s = build("Ridge", X, y_reg, n_bits=4)
    fidelity = fhe_fidelity_report(ridge, X, y_reg)
    interval, conformal_s = timed(
        "interval", split_conformal_regression_interval, ridge, X, y_reg, alpha=0.1
    )
    return {
        "compile_s": compile_s,
        "relative_mae": fidelity.predictions["relative_mae"],
        "mae_reference": fidelity.regression["mae_reference"],
        "mae_simulated": fidelity.regression["mae_simulated"],
        "r2_reference": fidelity.regression["r2_reference"],
        "r2_simulated": fidelity.regression["r2_simulated"],
        "max_integer_bit_width": fidelity.fhe["circuit"]["maximum_integer_bit_width"],
        "conformal": {
            "q_level": round(interval.q_level, 6),
            "quantile": round(interval.quantile, 4),
            "empirical_coverage": interval.empirical_coverage,
            "timing_s": conformal_s,
        },
    }


def main() -> int:
    X, y, y_reg = data()
    results = {
        "host": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "rows": int(len(X)),
            "features": int(X.shape[1]),
            "seed": SEED,
        },
        "classifier": classifier_section(X, y),
        "regressor": regression_section(X, y_reg),
    }

    # The SALib δ incompatibility that justifies the local estimator.
    try:
        from SALib.analyze import delta
        from SALib.sample import latin

        problem = {"num_vars": 2, "names": ["a", "b"], "bounds": [[0, 1], [0, 1]]}
        samples = latin.sample(problem, 64, seed=SEED)
        delta.analyze(problem, samples, samples[:, 0] + samples[:, 1], num_resamples=4, seed=SEED)
        results["salib_delta"] = "ok"
    except Exception as error:  # recorded, not swallowed
        results["salib_delta"] = f"{type(error).__name__}: {error}"

    output = HERE / "p5_explainability.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
