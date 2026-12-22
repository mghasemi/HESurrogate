"""Measure one end-to-end API journey and write ``benchmarks/api_flow.json``.

What this records (all on this host, one run, no cherry-picking):

* control-plane latencies: partition upload, tier-2 EDA, a 2-evaluation search job, a
  compilation job;
* artifact sizes: ``preprocessor.joblib``, ``client.zip``, ``server.zip``, the manifest;
* the key/ciphertext economy: serialized evaluation-key bytes, ciphertext bytes per row,
  encrypted inference milliseconds per row, decryption milliseconds per row;
* the agreement between the encrypted decisions and the simulated ones.

Run it as a file (``python benchmarks/api_flow.py``) — the job subsystem spawns children, and
a child re-imports this module, so the work must sit behind ``if __name__ == "__main__"``.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from starlette.testclient import TestClient

# Run from the repository root: the control plane is a host application, not a package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.config import settings  # noqa: E402
from api.main import create_app  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / "api_flow.json"


def _wait(client: TestClient, job_id: str, timeout: float = 600.0) -> dict:
    deadline = time.monotonic() + timeout
    record: dict = {}
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            return {
                "status": record.get("status"),
                "result": record.get("result"),
                "error": record.get("error"),
            }
        time.sleep(0.25)
    raise RuntimeError(f"job {job_id} did not finish in {timeout:.0f}s")


def _timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return (time.perf_counter() - started) * 1000.0, value


def run_flow() -> dict:
    client = TestClient(create_app(mount_runtime=False))
    task = f"bench-{uuid.uuid4().hex[:8]}"
    rng = np.random.default_rng(11)
    n = 40
    X = np.vstack([rng.normal(0, 1, (n, 4)), rng.normal(2.5, 1, (n, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * n + [1.0] * n
    payload = frame.to_csv(index=False).encode()

    measurements: dict = {"task": task, "rows": int(len(frame)), "features": 4}
    upload_ms = []
    for name in ("train", "calibration", "test"):
        elapsed, response = _timed(
            client.post,
            f"/api/datasets/{task}/partitions",
            files={"file": (f"{name}.csv", payload, "text/csv")},
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201, response.text
        upload_ms.append(elapsed)
    measurements["upload_ms"] = round(sum(upload_ms) / len(upload_ms), 2)

    elapsed, eda = _timed(
        client.get, f"/api/datasets/{task}/train/preprocessing", params={"tier": 2}
    )
    assert eda.status_code == 200
    measurements["eda_tier2_ms"] = round(elapsed, 1)

    started = time.perf_counter()
    launched = client.post(
        f"/api/experiments/{task}/run",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
            "search": {"cv": 2, "max_iter": 2, "min_evals": 2},
        },
    )
    assert launched.status_code == 202, launched.text
    search = _wait(client, launched.json()["job_id"])
    measurements["search_job_ms"] = round((time.perf_counter() - started) * 1000.0, 0)
    assert search["status"] == "completed", search.get("error")
    board = client.get(f"/api/experiments/{task}/{launched.json()['job_id']}/leaderboard").json()[
        "leaderboard"
    ]
    measurements["search"] = {
        "n_bits": board["n_bits"],
        "max_integer_bit_width": board["max_integer_bit_width"],
        "programmable_bootstrap_count": board["programmable_bootstrap_count"],
        "accuracy_clear": board["accuracy_clear"],
        "accuracy_simulated": board["accuracy_simulated"],
        "clear_vs_simulated_delta": board["clear_vs_simulated_delta"],
        "trials": board["trials"],
    }

    started = time.perf_counter()
    compiled = client.post(
        f"/api/bundles/{task}/v1/compile",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
        },
    )
    assert compiled.status_code == 202, compiled.text
    compile_record = _wait(client, compiled.json()["job_id"])
    measurements["compile_job_ms"] = round((time.perf_counter() - started) * 1000.0, 0)
    assert compile_record["status"] == "completed", compile_record.get("error")
    measurements["compile"] = {
        "passed": compile_record["result"]["passed"],
        "verified": compile_record["result"]["verified"],
        "target": compile_record["result"]["target"],
        "stage_compilation_seconds": compile_record["result"]["stage"]["compilation"]["seconds"]
        if isinstance(compile_record["result"]["stage"].get("compilation"), dict)
        else None,
    }

    from hesurrogate.bundle.registry import HEModelRegistry

    registry = HEModelRegistry(settings.registry_dir)
    bundle_dir = registry.bundle_path(task, "v1")
    measurements["artifacts"] = {
        name: (bundle_dir / name).stat().st_size
        for name in ("preprocessor.joblib", "client.zip", "server.zip", "quantized_model.joblib")
        if (bundle_dir / name).is_file()
    }
    manifest = next(bundle_dir.glob("*.hebundle.manifest.json"))
    measurements["artifacts"]["manifest.json"] = manifest.stat().st_size

    specs = client.get(f"/api/models/{task}/v1/client-specs")
    assert specs.status_code == 200
    measurements["client_specs_bytes"] = len(specs.content)

    from hesurrogate.runtime.client import HEModelClient

    directory = Path(tempfile.mkdtemp(prefix="api-bench-"))
    with zipfile.ZipFile(io.BytesIO(specs.content)) as archive:
        archive.extractall(directory)
    model_client = HEModelClient(directory)
    keygen_started = time.perf_counter()
    model_client.generate_keys()
    measurements["client_keygen_ms"] = round((time.perf_counter() - keygen_started) * 1000.0, 0)
    keys = model_client.evaluation_keys()
    measurements["evaluation_key_bytes"] = len(keys)

    uploaded = client.post(
        f"/api/keys/{task}/v1", content=keys, headers={"content-type": "application/octet-stream"}
    )
    assert uploaded.status_code == 201, uploaded.text
    key_uid = uploaded.json()["key_uid"]

    rows = X[:5]
    encrypt_started = time.perf_counter()
    request = model_client.prepare_request(rows)
    measurements["client_encrypt_ms"] = round((time.perf_counter() - encrypt_started) * 1000.0, 1)
    measurements["ciphertext_bytes_per_row"] = round(
        sum(len(item) for item in request.payloads) / len(request.payloads), 1
    )

    def send(encrypted):
        response = client.post(
            f"/api/inference/{task}/v1/predict-fhe",
            files=[
                ("payloads", (f"row-{index}.bin", item, "application/octet-stream"))
                for index, item in enumerate(encrypted.payloads)
            ],
            headers={"X-Key-UID": key_uid},
        )
        assert response.status_code == 200, response.text
        return response.content

    response = send(request)
    # The client's own decrypt path is what a user pays for; time it separately.
    decrypt_started = time.perf_counter()
    values = model_client.decrypt(response, n_rows=request.n_rows)
    measurements["client_decrypt_ms"] = round((time.perf_counter() - decrypt_started) * 1000.0, 1)

    executed = np.asarray(model_client.predict(rows, send)).ravel()
    bundle = registry.load_version(task, "v1", verify=True)
    bundle.recompile(rows)
    simulated = np.asarray(bundle.pipeline.predict_simulate(rows)).ravel()
    measurements["agreement"] = {
        "rows": int(len(rows)),
        "encrypted_equals_simulated": bool(np.array_equal(executed, simulated)),
        "decrypted_outputs": int(np.asarray(values).size),
    }

    elapsed, gate = _timed(
        client.post,
        f"/api/gates/{task}/v1/evaluate",
        json={"partition": "test", "min_accuracy": 0.5},
    )
    assert gate.status_code == 200, gate.text
    measurements["gates_ms"] = round(elapsed, 0)
    measurements["gates"] = {
        "passed": gate.json()["passed"],
        "failed_gates": gate.json()["failed_gates"],
        "mode": gate.json()["mode"],
    }
    measurements["environment"] = {
        "registry_root": str(settings.registry_dir),
        "job_isolation": settings.job_isolation,
    }
    return measurements


if __name__ == "__main__":
    result = run_flow()
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"\nwritten to {OUTPUT}")
