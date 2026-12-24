"""Federation benchmark (F5.4 serving measurements; F6.5 extends with aggregation/DP).

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p9_federation.py

Measures, for one compiled circuit (depth-3 DecisionTree, n_bits=4) and two independent
clients holding their own key pairs: keygen time and evaluation-key bytes, per-row
encrypt / HTTP round-trip / decrypt latency, encrypted-label agreement with simulation,
and the server-side evaluation-key deserialization cost versus a cached-key run. All
numbers are measured on this host; no timing claims live in docstrings.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Settings resolve HESURROGATE_API_HOME at import time; keep the run out of ./var.
os.environ.setdefault("HESURROGATE_API_HOME", tempfile.mkdtemp(prefix="p9-federation-api-"))

from sklearn.preprocessing import StandardScaler  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from api.config import settings  # noqa: E402
from api.main import create_app  # noqa: E402
from hesurrogate.adapters.catalog import get_fhe_estimator  # noqa: E402
from hesurrogate.bundle.he_bundle import HEModelBundle  # noqa: E402
from hesurrogate.bundle.registry import HEModelRegistry  # noqa: E402
from hesurrogate.core.split import SplitFHEPipeline  # noqa: E402
from hesurrogate.runtime.client import HEModelClient  # noqa: E402
from hesurrogate.runtime.server import HEModelServer  # noqa: E402
from hesurrogate.runtime.server.server import deserialize_evaluation_keys  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 0
ROWS_PER_CLIENT = 2


def data(n: int = 40):
    rng = np.random.default_rng(SEED)
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.5, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    order = np.random.default_rng(SEED + 1).permutation(len(y))
    return X[order], y[order]


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 6)


def main() -> int:
    X, y = data()
    results: dict = {
        "host": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "rows_per_client": ROWS_PER_CLIENT,
            "features": int(X.shape[1]),
            "seed": SEED,
        },
        "bundle": {},
        "clients": [],
        "key_load": {},
    }
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "DecisionTreeClassifier", n_bits=4, max_depth=3, random_state=0
                ),
            ),
        ]
    ).fit(X, y)
    _, compile_seconds = timed(pipeline.compile, X)
    registry = HEModelRegistry(settings.registry_dir)
    version, register_seconds = timed(
        registry.register,
        HEModelBundle(pipeline=pipeline, task_name="p9-federation"),
    )
    task = "p9-federation"
    bundle_dir = registry.bundle_path(task, version)
    results["bundle"] = {
        "task": task,
        "version": version,
        "compile_s": compile_seconds,
        "register_s": register_seconds,
        "bytes": {
            name: (bundle_dir / name).stat().st_size
            for name in ("client.zip", "server.zip", "preprocessor.joblib",
                         "quantized_model.joblib")
        },
        "programmable_bootstrap_count": int(
            getattr(pipeline.fhe_circuit_, "programmable_bootstrap_count", 0)
        ),
    }

    http = TestClient(create_app(mount_runtime=False))
    specs_response = http.get(f"/api/models/{task}/{version}/client-specs")
    assert specs_response.status_code == 200, specs_response.text
    specs_dir = Path(tempfile.mkdtemp(prefix="p9-federation-specs-")) / "specs"
    with zipfile.ZipFile(io.BytesIO(specs_response.content)) as archive:
        archive.extractall(specs_dir)
    rows = X[:ROWS_PER_CLIENT]
    simulated_labels = np.asarray(pipeline.predict_simulate(rows)).ravel()

    client_keys = []
    sample_requests = []
    for name in ("client-a", "client-b"):
        key_root = Path(tempfile.mkdtemp(prefix=f"{name}-")) / "keys"
        client = HEModelClient(specs_dir, key_dir=key_root)
        _, keygen_seconds = timed(client.generate_keys)
        serialized_keys = client.evaluation_keys()
        upload_response = http.post(
            f"/api/keys/{task}/{version}",
            content=serialized_keys,
            headers={"content-type": "application/octet-stream"},
        )
        assert upload_response.status_code == 201, upload_response.text
        key_uid = upload_response.json()["key_uid"]
        client_keys.append(serialized_keys)

        encrypt_s: list[float] = []
        http_s: list[float] = []
        decrypt_s: list[float] = []
        labels: list[int] = []
        for index in range(ROWS_PER_CLIENT):
            request, encrypt_elapsed = timed(client.prepare_request, rows[index : index + 1])
            if index == 0:
                sample_requests.append(request)

            def post(request=request, index=index, key_uid=key_uid):
                return http.post(
                    f"/api/inference/{task}/{version}/predict-fhe",
                    files=[
                        ("payloads", (f"row-{j}.bin", payload, "application/octet-stream"))
                        for j, payload in enumerate(request.payloads)
                    ],
                    headers={"X-Key-UID": key_uid},
                )

            response, http_elapsed = timed(post)
            assert response.status_code == 200, response.text
            values, decrypt_elapsed = timed(
                client.decrypt, response.content, n_rows=request.n_rows
            )
            encrypt_s.append(encrypt_elapsed)
            http_s.append(http_elapsed)
            decrypt_s.append(decrypt_elapsed)
            labels.append(int(np.argmax(values[0])))
        results["clients"].append(
            {
                "name": name,
                "key_uid": key_uid,
                "keygen_s": keygen_seconds,
                "evaluation_key_bytes": len(serialized_keys),
                "encrypt_s_per_row": encrypt_s,
                "http_roundtrip_s_per_row": http_s,
                "decrypt_s_per_row": decrypt_s,
                "labels": labels,
                "labels_match_simulate": bool(
                    np.array_equal(np.asarray(labels), simulated_labels)
                ),
            }
        )

    # Key deserialization cost vs a cached-key server run (F5.3 evidence).
    parse_times = [
        timed(deserialize_evaluation_keys, client_keys[0])[1] for _ in range(3)
    ]
    direct_server = HEModelServer(bundle_dir)
    direct_server._load()
    probe = sample_requests[0]
    outputs_first, first_run_s = timed(
        direct_server.run, client_keys[0], probe.payloads
    )
    outputs_cached, cached_run_s = timed(
        direct_server.run, client_keys[0], probe.payloads
    )
    results["key_load"] = {
        "deserialize_s_median": sorted(parse_times)[1],
        "deserialize_s_runs": parse_times,
        "server_run_first_s": first_run_s,
        "server_run_cached_s": cached_run_s,
        "rows": len(probe.payloads),
        "cached_vs_first_ratio": (
            round(cached_run_s / first_run_s, 6) if first_run_s > 0 else None
        ),
        "outputs_agree": bool(outputs_first == outputs_cached),
        "cache_stats": direct_server.eval_key_cache_stats(),
    }
    output = HERE / "p9_federation.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
