"""End-to-end: dataset → search → compile → promote → client-specs → keys → encrypt → decrypt.

This is the workflow the API exists for, exercised as one sequence rather than as unit
assertions. It is marked ``fhe_execute`` because the last two steps keygen and run the
circuit; the earlier steps are plaintext search and ``fhe="simulate"`` scoring.

The comparison at the end is the only place in the suite where a *decrypted* answer is
checked against a simulated one. It is a decision-level equality on a linear 4-bit circuit,
which is the regime where this stack has reproduced exactly on every run.
"""

from __future__ import annotations

import io
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app

pytestmark = pytest.mark.fhe_execute


def _wait(client: TestClient, job_id: str, timeout: float = 300.0) -> dict:
    deadline = time.monotonic() + timeout
    record: dict = {}
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            return record
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} did not finish: {record.get('status')!r}")


def test_the_documented_journey_produces_a_decryptable_prediction():
    client = TestClient(create_app(mount_runtime=False))
    task = f"e2e-{uuid.uuid4().hex[:8]}"
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(2.5, 1, (30, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * 30 + [1.0] * 30

    # 1. Data: train, calibration (the inputset) and test.
    for name in ("train", "calibration", "test"):
        assert (
            client.post(
                f"/api/datasets/{task}/partitions",
                files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
                data={"name": name, "target": "y"},
            ).status_code
            == 201
        )

    # 2. Pre-flight advises before anything expensive runs.
    preflight = client.get(f"/api/datasets/{task}/preflight").json()
    assert preflight["blocking"] is False
    assert isinstance(preflight["fhe"], list)

    # 3. Search (plaintext outer loop, simulated scoring) as a job.
    launched = client.post(
        f"/api/experiments/{task}/run",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
            "search": {"cv": 2, "max_iter": 2, "min_evals": 2},
        },
    )
    assert launched.status_code == 202, launched.text
    search_record = _wait(client, launched.json()["job_id"])
    assert search_record["status"] == "completed", search_record.get("error")
    board = client.get(f"/api/experiments/{task}/{launched.json()['job_id']}/leaderboard").json()
    assert board["leaderboard"]["mode"] == "simulate"
    assert board["leaderboard"]["max_integer_bit_width"] >= 1

    # 4. Compile the version that will be served.
    compiled = client.post(
        f"/api/bundles/{task}/production/compile",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
            "calibration_partition": "calibration",
        },
    )
    assert compiled.status_code == 202, compiled.text
    compile_record = _wait(client, compiled.json()["job_id"])
    assert compile_record["status"] == "completed", compile_record.get("error")
    assert compile_record["result"]["passed"] is True

    # 5. Gates, then promotion to the alias the client will ask for.
    gate = client.post(
        f"/api/gates/{task}/production/evaluate",
        json={"partition": "test", "min_accuracy": 0.5, "require_encrypted_sanity": False},
    )
    assert gate.status_code == 200, gate.text
    assert gate.json()["passed"] is True, gate.json()["failed_gates"]
    promoted = client.post(f"/api/registry/{task}/production/promote", json={"state": "production"})
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["state"] == "production"

    # 6. The client fetches specs by lifecycle alias and generates its keypair locally.
    specs = client.get(f"/api/models/{task}/production/client-specs")
    assert specs.status_code == 200, specs.text
    assert specs.headers["X-Model-Version"] == "production"
    directory = Path(tempfile.mkdtemp(prefix="e2e-specs-"))
    with zipfile.ZipFile(io.BytesIO(specs.content)) as archive:
        archive.extractall(directory)

    from hesurrogate.runtime.client import HEModelClient

    model_client = HEModelClient(directory)
    model_client.generate_keys()
    key = client.post(
        f"/api/keys/{task}/production",
        content=model_client.evaluation_keys(),
        headers={"content-type": "application/octet-stream"},
    )
    assert key.status_code == 201, key.text
    key_uid = key.json()["key_uid"]

    # 7. Encrypt, execute, decrypt. The server never sees a feature row.
    rows = X[:4]

    def send(request):
        response = client.post(
            f"/api/inference/{task}/production/predict-fhe",
            files=[
                ("payloads", (f"row-{index}.bin", payload, "application/octet-stream"))
                for index, payload in enumerate(request.payloads)
            ],
            headers={"X-Key-UID": key_uid},
        )
        assert response.status_code == 200, response.text
        return response.content

    encrypted_labels = np.asarray(model_client.predict(rows, send)).ravel()

    # 8. The simulated reference for the same rows, from the same recorded model.
    from api.config import settings
    from hesurrogate.bundle.registry import HEModelRegistry

    registry = HEModelRegistry(settings.registry_dir)
    bundle = registry.load_version(task, "production", verify=True)
    bundle.recompile(rows)
    simulated = np.asarray(bundle.pipeline.predict_simulate(rows)).ravel()
    assert np.array_equal(encrypted_labels, simulated)

    # 9. The evidence trail recorded the artifacts this journey produced.
    project = client.post(
        "/api/projects",
        json={
            "title": f"e2e {task}",
            "question": "Does the served circuit reproduce the simulated decision?",
            "hypothesis": "Encrypted labels equal simulated labels for this circuit.",
            "task_name": task,
        },
    ).json()
    client.post(
        f"/api/projects/{project['project_id']}/evidence",
        json={
            "kind": "gate",
            "summary": "All gates passed on the test partition.",
            "refs": {
                "version": "production",
                "failed_gates": gate.json()["failed_gates"],
                "manifest_digest": compile_record["result"]["manifest_digest"],
            },
        },
    )
    stored = client.get(f"/api/projects/{project['project_id']}").json()
    assert stored["evidence"][0]["refs"]["version"] == "production"
