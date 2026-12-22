"""P8.2 benchmark suite: accuracy, compile, keygen, ciphertext size and latency.

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p8_suite.py

Every number is measured on the pinned stack (concrete-ml 1.9.0 / concrete-python 2.10.0).
The suite writes ``p8_suite.json`` and regenerates ``p8_suite.md`` from it, so the Markdown
table can never drift from the measurements.

Protocol, per (dataset, model):
  * stratified 75/25 split, seed 7;
  * fit on train, compile on train (the circuit's own inputset);
  * accuracy in three modes: ``float`` (unquantised reference where one exists), ``clear``
    (quantised graph, FHE off), ``simulate`` (compiled circuit replayed);
  * bundle it, then a real client/server round trip: keygen time, evaluation-key bytes,
    ciphertext bytes per row, and per-row encrypt / evaluate / decrypt latency;
  * circuit counters from the compiled ``Circuit`` (PBS, key switches, bit width, sizes).

A configuration that cannot be compiled or bundled is recorded as a failed row with its
error, not retried silently: "XGBoost did not compile on this budget" is a result.
"""

from __future__ import annotations

import json
import platform
import statistics
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters import get_fhe_estimator
from hesurrogate.adapters.neural import BrevitasQATClassifier
from hesurrogate.bundle import HEModelBundle, verify_he_bundle
from hesurrogate.core.objective import circuit_profile
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.runtime.client.client import HEModelClient
from hesurrogate.runtime.protocol import RemoteResponse
from hesurrogate.runtime.server.server import HEModelServer

HERE = Path(__file__).resolve().parent
SEED = 7
ENCRYPTED_ROWS = 5

DATASETS = {
    "breast_cancer": load_breast_cancer,
    "wine": load_wine,
    "iris": load_iris,
}


def model_factories() -> dict[str, callable]:
    return {
        "LogisticRegression": lambda: get_fhe_estimator(
            "LogisticRegression", n_bits=4, max_iter=300
        ),
        "DecisionTreeClassifier": lambda: get_fhe_estimator(
            "DecisionTreeClassifier", n_bits=4, max_depth=3, random_state=SEED
        ),
        "XGBClassifier": lambda: get_fhe_estimator(
            "XGBClassifier", n_bits=4, n_estimators=10, max_depth=2, random_state=SEED, n_jobs=1
        ),
        "BrevitasQATClassifier": lambda: BrevitasQATClassifier(
            n_bits=4, hidden=8, epochs=60, random_state=SEED
        ),
    }


def compile_kwargs(name: str) -> dict:
    # Only the torch/Brevitas/ONNX adapters accept rounding control (Phase 1.3).
    if name == "BrevitasQATClassifier":
        return {"rounding_threshold_bits": {"n_bits": 4, "method": "approximate"}}
    return {}


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, time.perf_counter() - started


def run_one(dataset: str, model: str) -> dict:
    loader = DATASETS[dataset]
    data = loader(as_frame=True)
    X = data.data.astype(float)
    y = data.target.to_numpy(dtype=int)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    row: dict = {
        "dataset": dataset,
        "model": model,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "n_test": int(len(yte)),
    }
    try:
        pipeline, fit_s = timed(
            lambda: SplitFHEPipeline(
                [("scaler", StandardScaler()), ("estimator", model_factories()[model]())]
            ).fit(Xtr, ytr)
        )
        row["fit_s"] = round(fit_s, 3)
        _, compile_s = timed(pipeline.compile, Xtr, **compile_kwargs(model))
        row["compile_s"] = round(compile_s, 3)

        profile = circuit_profile(pipeline)
        stats = profile.get("statistics") or {}
        row.update(
            {
                "pbs": profile["programmable_bootstrap_count"],
                "key_switches": profile["key_switch_count"],
                "max_bit_width": profile["max_integer_bit_width"],
                "complexity": profile["complexity"],
                "size_of_inputs": stats.get("size_of_inputs"),
                "size_of_outputs": stats.get("size_of_outputs"),
                "size_of_bootstrap_keys": stats.get("size_of_bootstrap_keys"),
            }
        )

        row["accuracy_float"] = float((pipeline.predict_float(Xte) == yte).mean())
        row["accuracy_clear"] = float((pipeline.predict_clear(Xte) == yte).mean())
        row["accuracy_simulate"] = float((pipeline.predict_simulate(Xte) == yte).mean())

        work = Path(tempfile.mkdtemp(prefix=f"p8-{dataset}-{model}-"))
        try:
            bundle = HEModelBundle(pipeline=pipeline, task_name=f"p8-{dataset}-{model}")
            path = bundle.save(work / "bundle.hebundle")
            row["bundle_verified"] = bool(verify_he_bundle(path)["verified"])
            row["bundle_server_zip_bytes"] = (path / "server.zip").stat().st_size

            client = HEModelClient(path, key_dir=work / "keys")
            _, keygen_s = timed(client.generate_keys)
            row["keygen_s"] = round(keygen_s, 3)
            row["evaluation_keys_bytes"] = len(client.evaluation_keys())
            server = HEModelServer(path)

            encrypt_s, evaluate_s, decrypt_s, sizes = [], [], [], []
            for index in range(min(ENCRYPTED_ROWS, len(yte))):
                request, encrypt_one = timed(client.prepare_request, Xte[index : index + 1])
                sizes.append(sum(len(payload) for payload in request.payloads))
                response, evaluate_one = timed(
                    server.run, request.evaluation_keys, request.payloads
                )
                encrypted, decrypt_one = timed(
                    client.decrypt, RemoteResponse(tuple(response)), n_rows=1
                )
                encrypt_s.append(encrypt_one)
                evaluate_s.append(evaluate_one)
                decrypt_s.append(decrypt_one)

            row["ciphertext_bytes_per_row"] = int(statistics.mean(sizes))
            row["encrypt_s_per_row"] = round(statistics.mean(encrypt_s), 5)
            row["evaluate_s_per_row"] = round(statistics.mean(evaluate_s), 5)
            row["decrypt_s_per_row"] = round(statistics.mean(decrypt_s), 5)
            row["encrypted_roundtrip_s_per_row"] = round(
                statistics.mean(
                    e + v + d for e, v, d in zip(encrypt_s, evaluate_s, decrypt_s, strict=True)
                ),
                5,
            )
        except Exception as exc:  # noqa: BLE001 - a compiled model that cannot be packaged
            # The model compiled and was scored above; only packaging failed. Keep the
            # numbers that exist and say which step stopped, instead of dropping the row.
            row["bundle_status"] = "failed"
            row["bundle_error"] = f"{type(exc).__name__}: {exc}"[:300]
        else:
            row["bundle_status"] = "ok"
        row["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a failed configuration is a result
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"[:400]
        row.setdefault("traceback_tail", traceback.format_exc().splitlines()[-1][:200])
    return row


def to_markdown(rows: list[dict]) -> str:
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}" if value < 10 else f"{value:.1f}"
        return f"{value}"

    header = (
        "| dataset | model | status | bundle | acc sim | acc clear | acc float | PBS | "
        "bit width | compile s | keygen s | ct bytes/row | eval s/row | round trip s/row |"
    )
    lines = [header, "|" + " :--- |" * 14]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["model"],
                    row["status"],
                    cell(row.get("bundle_status")),
                    cell(row.get("accuracy_simulate")),
                    cell(row.get("accuracy_clear")),
                    cell(row.get("accuracy_float")),
                    cell(row.get("pbs")),
                    cell(row.get("max_bit_width")),
                    cell(row.get("compile_s")),
                    cell(row.get("keygen_s")),
                    cell(row.get("ciphertext_bytes_per_row")),
                    cell(row.get("evaluate_s_per_row")),
                    cell(row.get("encrypted_roundtrip_s_per_row")),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    started = time.perf_counter()
    rows = []
    for dataset in DATASETS:
        for model in model_factories():
            print(f"· {dataset} / {model}", flush=True)
            rows.append(run_one(dataset, model))
    payload = {
        "host": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "seed": SEED,
            "encrypted_rows": ENCRYPTED_ROWS,
            "wall_seconds": round(time.perf_counter() - started, 1),
        },
        "rows": rows,
        "failures": [
            f"{r['dataset']}/{r['model']}: {r['error']}"
            for r in rows
            if r["status"] == "failed"
        ],
        "bundle_failures": [
            f"{r['dataset']}/{r['model']}: {r['bundle_error']}"
            for r in rows
            if r.get("bundle_status") == "failed"
        ],
    }
    (HERE / "p8_suite.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (HERE / "p8_suite.md").write_text(to_markdown(rows))
    print(to_markdown(rows))
    print("failures:", payload["failures"] or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
