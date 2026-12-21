"""P6.2b.1 measurement run: hybrid compile, bundle size, verification, simulate gate.

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p6b_hybrid.py
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from hesurrogate.adapters.hybrid import HybridSplitPipeline
from hesurrogate.bundle.hybrid_bundle import HybridHEBundle, verify_hybrid_bundle
from hesurrogate.compiler.hybrid_stage import HybridCompilerStage

HERE = Path(__file__).resolve().parent
SEED = 0


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 4)


def run_case(module_names: list[str], X: np.ndarray, n_bits: int) -> dict:
    torch.manual_seed(SEED)
    pipeline = HybridSplitPipeline(
        MLP().eval(), module_names, model_name="mlp", task="classifier"
    )
    stage = HybridCompilerStage()
    calibration = stage.calibrate(pipeline, X)
    _, compile_seconds = timed(pipeline.compile, X[:1], n_bits=n_bits)
    verification, verify_seconds = timed(stage.verify, pipeline, X[:5], max_rows=5)
    summary = pipeline.fhe_summary()

    root = Path(tempfile.mkdtemp(prefix="p6b-bench-"))
    bundle_path = root / "mlp.hybridbundle"
    _, save_seconds = timed(
        HybridHEBundle(pipeline=pipeline, task_name="hybrid-toy").save, bundle_path
    )
    _, verify_bundle_seconds = timed(verify_hybrid_bundle, bundle_path)
    files = {
        str(path.relative_to(bundle_path)): path.stat().st_size
        for path in sorted(bundle_path.rglob("*"))
        if path.is_file()
    }
    return {
        "modules": module_names,
        "n_bits": n_bits,
        "compile_s": compile_seconds,
        "calibration_warnings": calibration.warnings,
        "verify_s": verify_seconds,
        "decisions_agree_fraction": verification.decisions_agree_fraction,
        "passed": verification.passed,
        "profiles": summary["modules"],
        "bundle_save_s": save_seconds,
        "bundle_verify_s": verify_bundle_seconds,
        "bundle_bytes": files,
        "complete_model_omitted": bool(
            json.loads(
                next(bundle_path.glob("*.manifest.json")).read_text(encoding="utf-8")
            )["configuration"]["fhe"]["complete_model"]
        ),
    }


def main() -> int:
    X = np.random.default_rng(SEED).normal(size=(40, 4))
    results = {
        "host": {
            "python": __import__("sys").version.split()[0],
            "torch": torch.__version__,
            "rows": int(len(X)),
            "features": 4,
            "seed": SEED,
        },
        "one_segment": run_case(["linear1"], X, 4),
        "two_segments": run_case(["linear1", "linear2"], X, 4),
    }
    output = HERE / "p6b_hybrid.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "host"}, indent=2)[:4000])
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
