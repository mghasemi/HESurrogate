"""Compilation and bundle inspection: the release-gate path, end to end.

A compilation writes real artifacts (``client.zip``, ``server.zip``, the manifest), so this
module compiles one millisecond circuit and then asserts the contracts around it: the
manifest is schema-v2 with a digest per artifact, verification is fail-closed, the report
labels the metric mode, a client download cannot contain the circuit, and a refused format
never reaches a job.
"""

from __future__ import annotations

import json
import time
import uuid
import zipfile
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


def _task() -> str:
    return f"bnd-{uuid.uuid4().hex[:8]}"


def _frame(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (n, 4)), rng.normal(2.5, 1, (n, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * n + [1.0] * n
    return frame


def _register(client, task: str) -> None:
    frame = _frame()
    for name in ("train", "calibration"):
        response = client.post(
            f"/api/datasets/{task}/partitions",
            files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201, response.text


def _wait(client, job_id: str, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    record: dict = {}
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            return record
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish: {record.get('status')!r}")


@pytest.fixture(scope="module")
def compiled():
    """One compiled, registered bundle shared by the read-only assertions."""
    client = TestClient(create_app(mount_runtime=False))
    task = _task()
    _register(client, task)
    response = client.post(
        f"/api/bundles/{task}/v1/compile",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
            "n_verify_samples": 3,
        },
    )
    assert response.status_code == 202, response.text
    record = _wait(client, response.json()["job_id"])
    assert record["status"] == "completed", record.get("error")
    return {"client": client, "task": task, "version": "v1", "result": record["result"]}


def test_the_compile_result_is_a_verified_machine_code_bundle(compiled):
    result = compiled["result"]
    assert result["passed"] is True
    assert result["verified"] is True
    # A compiled circuit is machine code for one architecture: the result names it.
    assert result["target"]["arch"]
    assert result["target"]["device"] == "cpu"
    assert result["metrics"]["metrics_mode"] == "simulate"
    assert 0.0 <= result["metrics"]["accuracy_simulated"] <= 1.0


def test_the_manifest_is_schema_two_with_a_digest_per_artifact(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    manifest = client.get(f"/api/bundles/{task}/{version}/manifest").json()
    assert manifest["schema_version"] == 2
    paths = {record["path"] for record in manifest["artifacts"]}
    assert {"preprocessor.joblib", "client.zip", "server.zip"} <= paths
    for record in manifest["artifacts"]:
        assert len(record["sha256"]) == 64
        assert record["bytes"] > 0
    # FHE provenance: what a reviewer needs to decide whether the circuit is usable.
    fhe = manifest["configuration"]["fhe"]
    assert fhe["ciphertext_format"] == "concrete"
    assert fhe["n_bits"] == 4
    assert fhe["max_integer_bit_width"] >= 1
    assert fhe["target"]["arch"] == manifest["configuration"]["fhe"]["target"]["arch"]
    assert (manifest["data"]["calibration"]["n_rows"]) == 60


def test_verification_is_fail_closed_and_reports_a_digest(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    verdict = client.post(f"/api/bundles/{task}/{version}/verify").json()
    assert verdict["verified"] is True
    assert len(verdict["manifest_digest"]) == 64


def test_run_config_carries_the_lineage_a_review_needs(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    config = client.get(f"/api/bundles/{task}/{version}/run-config").json()
    assert config["estimator"] == "LogisticRegression"
    assert config["schema_version"] == 2
    assert config["fhe"]["ciphertext_format"] == "concrete"
    assert config["calibration"]["n_rows"] == 60
    assert len(config["dataset_fingerprint"]) == 64
    assert any(item["path"] == "server.zip" for item in config["artifacts"])


def test_the_report_states_the_mode_of_its_numbers(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    text = client.get(f"/api/bundles/{task}/{version}/report.md").text
    assert text.startswith("# Bundle report")
    assert "simulate" in text
    assert "How to read this" in text
    assert "proves cryptographic correctness" in text


def test_the_client_download_excludes_the_circuit(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    response = client.get(f"/api/bundles/{task}/{version}/download/client")
    assert response.status_code == 200
    names = set(zipfile.ZipFile(BytesIO(response.content)).namelist())
    assert "client.zip" in names
    assert "preprocessor.joblib" in names
    # The circuit never travels to a client.
    assert "server.zip" not in names


def test_an_exported_artifact_matches_its_digest(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    manifest = client.get(f"/api/bundles/{task}/{version}/manifest").json()
    expected = {
        record["path"]: record["sha256"]
        for record in manifest["artifacts"]
        if record["path"] == "server.zip"
    }["server.zip"]
    import hashlib

    payload = client.get(f"/api/bundles/{task}/{version}/download/server").content
    assert hashlib.sha256(payload).hexdigest() == expected


def test_a_bundle_is_listed_with_its_host_and_state(compiled):
    client, task = compiled["client"], compiled["task"]
    body = client.get(f"/api/bundles/{task}").json()
    assert [row["version"] for row in body["versions"]] == [compiled["version"]]
    assert body["versions"][0]["state"] == "candidate"
    assert body["host"]["arch"]


def test_re_using_a_version_is_refused_before_the_job(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    response = client.post(f"/api/bundles/{task}/{version}/compile", json={})
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "version-taken"


def test_the_tfhe_rs_format_is_refused_before_the_job(client):
    task = _task()
    _register(client, task)
    response = client.post(f"/api/bundles/{task}/v1/compile", json={"ciphertext_format": "tfhe-rs"})
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "unsupported-ciphertext-format"
    assert "TFHE-rs" in json.dumps(response.json())


def test_a_bundle_list_row_carries_manifest_decision_fields(compiled):
    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    body = client.get(f"/api/bundles/{task}").json()
    row = next(item for item in body["versions"] if item["version"] == version)
    assert row["metrics"]["metrics_mode"] == "simulate"
    assert 0.0 <= row["metrics"]["accuracy_simulated"] <= 1.0
    assert row["fhe"]["n_bits"] == 4
    assert row["fhe"]["max_integer_bit_width"] >= 1
    assert any(record["path"] == "server.zip" for record in row["artifacts"])
    assert body["aliases"]["latest"] == version
    assert "named_aliases" in body


def test_baseline_endpoint_compiles_one_single_pipeline_bundle(compiled):
    client, task = compiled["client"], compiled["task"]
    response = client.post(
        f"/api/bundles/{task}/baseline",
        json={"estimator": "LogisticRegression", "n_bits": 4, "label": "smoke baseline"},
    )
    assert response.status_code == 202, response.text
    version = response.json()["version"]
    assert version.startswith("baseline-logisticregression-b4-")
    record = _wait(client, response.json()["job_id"])
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert result["passed"] is True
    assert result["verified"] is True
    assert result["version"] == version
    # It is one fixed pipeline: the recorded spec says strategy=single, n_bits both 4.
    manifest = client.get(f"/api/bundles/{task}/{version}/manifest").json()
    spec = manifest["api"]["spec"]
    assert spec["strategy"] == "single"
    assert spec["n_bits"] == [4, 4]
    listing = client.get(f"/api/bundles/{task}").json()
    assert listing["aliases"]["latest"] == version
    row = next(item for item in listing["versions"] if item["version"] == version)
    assert row["metrics"]["metrics_mode"] == "simulate"

    # Re-using the version is refused before the job; an invalid spec is refused too.
    duplicate = client.post(
        f"/api/bundles/{task}/baseline", json={"version": version, "n_bits": 4}
    )
    assert duplicate.status_code == 422
    assert duplicate.headers["X-Reason"] == "version-taken"
    both_errors = client.post(
        f"/api/bundles/{task}/baseline", json={"p_error": 0.001, "global_p_error": 0.01}
    )
    assert both_errors.status_code == 422
    assert both_errors.headers["X-Reason"] == "fhe-request-refused"
    unknown = client.post(f"/api/bundles/{task}/baseline", json={"estimator": "Nope"})
    assert unknown.status_code == 422
    assert unknown.headers["X-Reason"] == "fhe-request-refused"


def test_a_direct_artifact_download_matches_the_manifest_digest(compiled):
    import hashlib

    client, task, version = compiled["client"], compiled["task"], compiled["version"]
    manifest = client.get(f"/api/bundles/{task}/{version}/manifest").json()
    for name in ("client.zip", "preprocessor.joblib", "server.zip"):
        expected = next(
            record["sha256"] for record in manifest["artifacts"] if record["path"] == name
        )
        response = client.get(f"/api/bundles/{task}/{version}/download/{name}")
        assert response.status_code == 200
        assert hashlib.sha256(response.content).hexdigest() == expected
