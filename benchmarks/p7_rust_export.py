"""P7 measurement run: build and execute the generated Rust crate, compare with simulation.

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p7_rust_export.py

Requires a Rust toolchain reachable through ``cargo`` (set ``CARGO=/path/to/cargo`` if it
is not on ``PATH``) and the environment measured in ``docs/guides/interoperability.md``:
``RUSTUP_HOME``/``CARGO_HOME`` for a scratch toolchain, OpenSSL headers (``OPENSSL_DIR``
or libssl-dev), and nightly or ``RUSTC_BOOTSTRAP=1`` for ``concrete`` 2.10.1-rc1's
``#![feature(file_lock)]``. Writes ``benchmarks/p7_rust_export.json``.

What it measures: a 4-bit depth-2 DecisionTree bundle saved with ``rust_export=True``; the
generated crate built and run as written (all-zero input); then an argv driver added to the
same crate and run on 5 quantized rows, each compared with ``fhe_circuit.simulate`` on the
same integer input.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from interop_gate import gate_status
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import HEModelBundle
from hesurrogate.bundle.rust_export import mlir_export_summary
from hesurrogate.core.split import SplitFHEPipeline

HERE = Path(__file__).resolve().parent
SEED = 0


def _cargo() -> str:
    cargo = os.environ.get("CARGO") or shutil.which("cargo")
    if cargo is None:
        raise SystemExit(
            "[experimental] interop gate (non-gating for releases): no cargo on PATH: "
            "install Rust or set CARGO=/path/to/cargo (see docs/guides/interoperability.md)"
        )
    return cargo


def _run(command: list[str], cwd: Path, timeout: int = 900) -> tuple[int, str, float]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    started = time.perf_counter()
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, env=env, timeout=timeout
    )
    elapsed = round(time.perf_counter() - started, 3)
    return completed.returncode, (completed.stdout + completed.stderr), elapsed


def _parse_generated_output(text: str, name: str) -> tuple[list[int], list[int]]:
    pattern = re.compile(rf"{re.escape(name)}: dims \[([^\]]*)\] values \[([^\]]*)\]")
    match = pattern.search(text)
    if match is None:
        raise SystemExit(f"unexpected crate output:\n{text[-2000:]}")
    dims = [int(part) for part in match.group(1).split(",") if part.strip()]
    values = [int(part) for part in match.group(2).split(",") if part.strip()]
    return dims, values


def _driver_main(summary: dict) -> str:
    fn = summary["functions"][0]
    name = fn["name"]
    port = fn["inputs"][0]
    shape = port["shape"]
    total = int(np.prod(shape))
    dims = ", ".join(str(dim) for dim in shape)
    rust_type = "u64" if not port.get("signed") and port.get("integer_precision") == 64 else "i64"
    return f"""use concrete::common::Tensor;

mod precompile {{
    concrete_macro::from_concrete_python_export_zip!("server.zip");
}}

fn main() {{
    let values: Vec<{rust_type}> = std::env::args()
        .skip(1)
        .map(|v| v.parse().expect("integer argument"))
        .collect();
    assert_eq!(values.len(), {total});
    let mut secret_csprng = concrete::common::SecretCsprng::new(0u128);
    let mut encryption_csprng = concrete::common::EncryptionCsprng::new(0u128);
    let keyset = precompile::new_keyset(
        secret_csprng.pin_mut(),
        encryption_csprng.pin_mut(),
    );
    let client_keyset = keyset.get_client();
    let server_keyset = keyset.get_server();
    let encryption_csprng_0 = concrete::common::EncryptionCsprng::new(0u128);
    let mut client = precompile::client::{name}::ClientFunction::new(
        &client_keyset,
        encryption_csprng_0,
    );
    let mut server = precompile::server::{name}::ServerFunction::new();
    let input = Tensor::new(values, vec![{dims}]);
    let encrypted_input = client.prepare_inputs(input);
    let encrypted_output = server.invoke(&server_keyset, encrypted_input);
    let result = client.process_outputs(encrypted_output);
    for value in result.values() {{
        print!("{{value}} ");
    }}
    println!();
}}
"""


def main() -> int:
    print(
        "[experimental] interop gate (non-gating for releases): p7_rust_export measurement",
        file=sys.stderr,
    )
    cargo = _cargo()
    rustc = shutil.which("rustc") or str(Path(cargo).with_name("rustc"))

    rng = np.random.default_rng(SEED)
    X = np.vstack([rng.normal(0.0, 1.0, (30, 4)), rng.normal(3.0, 1.0, (30, 4))])
    y = np.array([0] * 30 + [1] * 30)
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "DecisionTreeClassifier", n_bits=4, max_depth=2, random_state=SEED
                ),
            ),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    estimator = pipeline.fhe_estimator
    circuit = estimator.fhe_circuit
    clear_all = np.asarray(pipeline.predict_clear(X)).ravel()
    q_all = np.asarray(
        estimator.quantize_input(pipeline.client_preprocessor.transform(X)), dtype=np.int64
    )
    # Choose rows from *both* classes so a constant output cannot pass the comparison.
    first_class = clear_all[0]
    other_classes = [label for label in sorted(set(clear_all.tolist())) if label != first_class]
    indices = [i for i, label in enumerate(clear_all) if label == first_class][:3]
    if other_classes:
        indices += [i for i, label in enumerate(clear_all) if label == other_classes[0]][:2]
    indices = sorted(indices)
    q_X = q_all[indices]
    row_labels = [int(clear_all[i]) for i in indices]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        bundle_path = HEModelBundle(pipeline=pipeline, task_name="p7-rust", metrics={}).save(
            work / "p7-rust.hebundle", rust_export=True
        )
        summary = mlir_export_summary(bundle_path)
        function = summary["functions"][0]
        name = function["name"]

        crate = work / "crate"
        shutil.copytree(bundle_path / "rust", crate)
        build_rc, build_out, build_s = _run([cargo, "build"], crate)
        if build_rc != 0:
            raise SystemExit(f"cargo build failed:\n{build_out[-4000:]}")
        binary = crate / "target" / "debug" / (crate / "Cargo.toml").read_text().split(
            'name = "'
        )[1].split('"')[0]
        run_rc, run_out, run_s = _run([str(binary)], crate)
        if run_rc != 0:
            raise SystemExit(f"generated crate run failed:\n{run_out[-4000:]}")
        dims, zero_values = _parse_generated_output(run_out, name)

        zero_input = np.zeros((1, q_X.shape[1]), dtype=np.int64)
        simulated_zero = np.asarray(circuit.simulate(zero_input)).ravel().tolist()

        # argv driver: same crate, main.rs replaced so the circuit sees the quantized rows.
        (crate / "src" / "main.rs").write_text(_driver_main(summary), encoding="utf-8")
        driver_rc, driver_out, driver_build_s = _run([cargo, "build"], crate)
        if driver_rc != 0:
            raise SystemExit(f"driver build failed:\n{driver_out[-4000:]}")

        rows = []
        for index, row in enumerate(q_X):
            simulated = np.asarray(circuit.simulate(row.reshape(1, -1))).ravel().tolist()
            rc, out, elapsed = _run([str(binary), *[str(int(v)) for v in row]], crate)
            if rc != 0:
                raise SystemExit(f"driver run failed on row {index}:\n{out[-2000:]}")
            rust_values = [int(value) for value in out.split()]
            rows.append(
                {
                    "row": int(index),
                    "source_index": int(indices[index]),
                    "clear_label": row_labels[index],
                    "quantized_input": [int(v) for v in row],
                    "python_simulate": simulated,
                    "rust": rust_values,
                    "agrees": rust_values == simulated,
                    "run_s": elapsed,
                }
            )

        json_files = sorted(item.name for item in (bundle_path / "rust").iterdir())
        report = {
            "gate": gate_status(),
            "host": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "seed": SEED,
                "cargo": _run([cargo, "--version"], crate)[1].strip(),
                "rustc": _run([rustc, "--version"], crate)[1].strip(),
                "rustc_bootstrap": os.environ.get("RUSTC_BOOTSTRAP"),
                "openssl_dir": os.environ.get("OPENSSL_DIR"),
            },
            "bundle": {
                "server_zip_sha256": hashlib.sha256(
                    (bundle_path / "server.zip").read_bytes()
                ).hexdigest(),
                "crate_server_zip_sha256": hashlib.sha256(
                    (crate / "server.zip").read_bytes()
                ).hexdigest(),
                "mlir_sha256": summary["mlir_sha256"],
                "rust_files": json_files,
                "functions": summary["functions"],
                "integer_width": function["inputs"][0]["integer_width"],
            },
            "build": {
                "profile": "debug",
                "cargo_build_s": build_s,
                "driver_build_s": driver_build_s,
                "binary_bytes": binary.stat().st_size,
            },
            "generated_main": {
                "dims": dims,
                "zero_values": zero_values,
                "python_simulate_zero": simulated_zero,
                "agrees": zero_values == simulated_zero,
                "run_s": run_s,
            },
            "rows": rows,
            "rows_agree": sum(1 for row in rows if row["agrees"]),
            "rows_total": len(rows),
            "distinct_outputs": sorted({tuple(row["rust"]) for row in rows}),
            "classes_covered": sorted(set(row_labels)),
        }
        out_path = HERE / "p7_rust_export.json"
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
