"""P7 measurement run: MLIR/Rust export and the TFHE-rs radix-format block.

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p7_interop.py

Everything here is measured on the pinned stack; nothing is copied from the design note.
The radix *import* is executed in a subprocess because it aborts the interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from interop_gate import gate_status
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.adapters.tfhers import TFHERSError, tfhe_rs_status
from hesurrogate.bundle.he_bundle import HEModelBundle, verify_he_bundle
from hesurrogate.bundle.rust_export import export_rust_crate, mlir_export_summary
from hesurrogate.core.split import SplitFHEPipeline

HERE = Path(__file__).resolve().parent
SEED = 0


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 4)


def tree_pipeline(n_bits: int = 8, n_features: int = 8) -> SplitFHEPipeline:
    X, y = make_classification(
        n_samples=200,
        n_features=n_features,
        n_informative=n_features // 2,
        n_redundant=0,
        n_classes=3,
        random_state=SEED,
    )
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "DecisionTreeClassifier", n_bits=n_bits, max_depth=3, random_state=SEED
                ),
            ),
        ]
    ).fit(X, y)
    return pipeline, X, y


def rust_export_section(work: Path) -> dict:
    pipeline, X, _ = tree_pipeline(n_bits=4)
    pipeline.compile(X)
    bundle = HEModelBundle(pipeline=pipeline, task_name="p7-rust", metrics={})
    started = time.perf_counter()
    path = bundle.save(work / "p7-rust.hebundle", rust_export=True)
    save_s = round(time.perf_counter() - started, 4)
    verdict, verify_s = timed(verify_he_bundle, path)

    summary = mlir_export_summary(path)
    with zipfile.ZipFile(path / "server.zip") as zf:
        server_inventory = {name: zf.getinfo(name).file_size for name in sorted(zf.namelist())}

    crate_root = path / "rust"
    crate_files = {
        str(item.relative_to(crate_root)): item.stat().st_size
        for item in sorted(crate_root.rglob("*"))
        if item.is_file()
    }
    first = export_rust_crate(path, work / "crate-a", crate_name="p7")
    second = export_rust_crate(path, work / "crate-b", crate_name="p7")
    return {
        "save_with_crate_s": save_s,
        "verify_s": verify_s,
        "bundle_bytes": {entry["path"]: entry["bytes"] for entry in verdict["artifacts"]},
        "rust_files": crate_files,
        "server_zip_inventory": server_inventory,
        "export": summary["export"],
        "portable": summary["portable"],
        "mlir_bytes": summary["mlir_bytes"],
        "mlir_sha256": summary["mlir_sha256"],
        "functions": summary["functions"],
        "is_simulated": summary["is_simulated"],
        "tfhers": summary["tfhers"],
        "crate_deterministic": first["files"] == second["files"],
        "crate_compiled": first["compiled_by_hesurrogate"],
    }


def tfhers_section() -> dict:
    out: dict = {}
    for label, fmt in (("concrete", None), ("tfhe_rs", "tfhe-rs")):
        pipeline, X, _ = tree_pipeline(n_bits=8)
        started = time.perf_counter()
        try:
            circuit = pipeline.compile(
                X, ciphertext_format=fmt, allow_unmeasured_tfhe_rs=fmt is not None
            )
        except TFHERSError as exc:  # pragma: no cover - only if the pin moved
            out[label] = {"refused": str(exc)[:200]}
            continue
        elapsed = round(time.perf_counter() - started, 4)
        entry = {
            "compile_s": elapsed,
            "pbs": circuit.programmable_bootstrap_count,
            "size_of_inputs": circuit.size_of_inputs,
            "size_of_outputs": circuit.size_of_outputs,
            "ciphertext_format": pipeline.fhe_summary()["ciphertext_format"],
        }
        if fmt is None:
            entry["clear_head"] = pipeline.predict_clear(X[:5]).tolist()
        else:
            status = tfhe_rs_status(pipeline.fhe_estimator)
            entry["stack_blocked"] = status["stack_blocked"]
            entry["concrete_python"] = status["concrete_python"]
            try:
                pipeline.predict_simulate(X[:5])
                entry["simulate"] = "ran"
            except Exception as exc:  # noqa: BLE001 - the point is the message
                entry["simulate"] = f"{type(exc).__name__}: {exc}"[:160]
            started = time.perf_counter()
            predicted = pipeline.predict_fhe(X[:5])
            entry["execute_5rows_s"] = round(time.perf_counter() - started, 3)
            entry["execute_head"] = np.asarray(predicted).ravel().tolist()
            entry["clear_head"] = pipeline.predict_clear(X[:5]).tolist()
            entry["execute_agrees_with_clear"] = bool(
                np.array_equal(np.asarray(predicted).ravel(), np.asarray(entry["clear_head"]))
            )
        out[label] = entry

    # The import itself: subprocess, because the panic aborts the interpreter.
    probe = HERE.parent / "tests" / "compiler" / "_tfhers_import_probe.py"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-u", str(probe)], capture_output=True, text=True, env=env, timeout=300
    )
    output = completed.stdout + completed.stderr
    out["radix_import"] = {
        "returncode": completed.returncode,
        "seconds": round(time.perf_counter() - started, 3),
        "panicked": "the size limit has been reached" in output,
        "import_attempted": "importing a" in output,
        "tail": output.strip().splitlines()[-1][:200] if output.strip() else "",
    }
    return out


def main() -> int:
    print(
        "[experimental] interop gate (non-gating for releases): p7_interop measurement",
        file=sys.stderr,
    )
    report: dict = {
        "host": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "seed": SEED,
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        report["rust_export"] = rust_export_section(work)
    report["tfhers"] = tfhers_section()
    report["gate"] = gate_status()
    (HERE / "p7_interop.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
