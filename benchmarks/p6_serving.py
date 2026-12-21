"""Phase 6 measurement run: serving cost, artifact sizes, and the process-hop overhead.

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p6_serving.py

The design note quotes ``p6_serving.json``; nothing here is estimated.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from starlette.testclient import TestClient

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import HEModelBundle
from hesurrogate.bundle.registry import HEModelRegistry
from hesurrogate.control.worker import run_in_subprocess
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.runtime.client import HEModelClient
from hesurrogate.runtime.protocol import RemoteResponse
from hesurrogate.runtime.server import HEModelServer, apply_thread_environment
from hesurrogate.runtime.server.app import create_app

HERE = Path(__file__).resolve().parent
SEED = 0


def data(n: int = 40):
    rng = np.random.default_rng(SEED)
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.5, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    order = np.random.default_rng(SEED + 1).permutation(len(y))
    return X[order], y[order]


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 4)


def main() -> int:
    X, y = data()
    root = Path(tempfile.mkdtemp(prefix="p6-bench-"))
    results: dict = {
        "host": {
            "python": __import__("sys").version.split()[0],
            "numpy": np.__version__,
            "rows": int(len(X)),
            "features": int(X.shape[1]),
            "seed": SEED,
        }
    }

    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=300)),
        ]
    ).fit(X, y)
    _, compile_seconds = timed(pipeline.compile, X)
    registry = HEModelRegistry(root / "registry")
    version, register_seconds = timed(
        registry.register, HEModelBundle(pipeline=pipeline, task_name="toy")
    )
    bundle_dir = registry.bundle_path("toy", version)
    results["bundle"] = {
        "compile_s": compile_seconds,
        "register_s": register_seconds,
        "bytes": {
            name: (bundle_dir / name).stat().st_size
            for name in ("client.zip", "server.zip", "preprocessor.joblib",
                         "quantized_model.joblib")
        },
    }

    client = HEModelClient(bundle_dir, key_dir=root / "keys")
    _, keygen_seconds = timed(client.generate_keys)
    request = client.prepare_request(X[:10])
    results["client"] = {
        "keygen_s": keygen_seconds,
        "evaluation_keys_bytes": len(request.evaluation_keys),
        "payload_bytes_per_row": [len(payload) for payload in request.payloads],
        "request_fingerprint_chars": len(request.fingerprint),
    }

    server = HEModelServer(bundle_dir)
    _, first_load_seconds = timed(server._load)
    outputs, run_seconds = timed(server.run, request.evaluation_keys, request.payloads)
    values, decrypt_seconds = timed(
        client.decrypt, RemoteResponse(tuple(outputs)), n_rows=len(outputs)
    )
    results["server"] = {
        "first_load_s": first_load_seconds,
        "run_10_rows_s": run_seconds,
        "run_s_per_row": round(run_seconds / len(outputs), 4),
        "decrypt_10_rows_s": decrypt_seconds,
        "response_bytes_per_row": [len(payload) for payload in outputs],
        "agreement_with_simulate": float(
            np.mean(
                np.allclose(
                    values,
                    pipeline.predict_proba_with(X[:10], fhe="simulate"),
                    atol=1e-6,
                )
            )
        ),
    }

    app = create_app(registry.root, threads=1)
    http = TestClient(app)
    _, specs_seconds = timed(
        lambda: http.get(f"/api/models/toy/{version}/client-specs")
    )
    specs_response = http.get(f"/api/models/toy/{version}/client-specs")
    files = [
        ("evaluation_keys", ("ek.bin", request.evaluation_keys, "application/octet-stream"))
    ] + [
        ("payloads", (f"p{index}.bin", payload, "application/octet-stream"))
        for index, payload in enumerate(request.payloads)
    ]
    _, http_seconds = timed(
        lambda: http.post(f"/api/models/toy/{version}/predict-fhe", files=files)
    )
    results["http"] = {
        "client_specs_s": specs_seconds,
        "client_specs_archive_bytes": len(specs_response.content),
        "predict_10_rows_s": http_seconds,
    }

    results["threads"] = apply_thread_environment(1)

    tree = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator(
                "DecisionTreeClassifier", n_bits=2, max_depth=3, random_state=0
            )),
        ]
    ).fit(X, y)
    tree.compile(X)
    statistics = dict(tree.fhe_circuit_.statistics)
    results["tree_circuit"] = {
        "programmable_bootstrap_count": int(tree.fhe_circuit_.programmable_bootstrap_count),
        "size_of_secret_keys": statistics.get("size_of_secret_keys"),
        "size_of_keyswitch_keys": statistics.get("size_of_keyswitch_keys"),
        "size_of_bootstrap_keys": statistics.get("size_of_bootstrap_keys"),
    }

    _, spawn_seconds = timed(run_in_subprocess, __import__("json").dumps, {"ping": True})
    results["process_hop_s"] = spawn_seconds

    output = HERE / "p6_serving.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
