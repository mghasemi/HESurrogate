"""Evaluation, explainability, gates and registry promotion over a compiled bundle.

Every route here needs a compiled circuit, and a compiled circuit cannot be pickled — so the
request's child process recompiles the bundle's recorded quantised model and the response
carries ``circuit_provenance.recompiled``. That flag is the difference between "I measured the
shipped circuit" and "I measured a fresh compile of the saved model", so it is asserted.

These are slow-tier-shaped tests (each request spawns a process and compiles); they stay in
the fast tier because the circuit is a 4-bit logistic regression that compiles in
milliseconds.
"""

from __future__ import annotations

import time
import uuid

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app


@pytest.fixture(scope="module")
def bundle():
    """One compiled, registered bundle plus the client that made it."""
    client = TestClient(create_app(mount_runtime=False))
    task = f"gates-{uuid.uuid4().hex[:8]}"
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(2.5, 1, (30, 4))])
    frame = pd.DataFrame(X, columns=[f"f{index}" for index in range(4)])
    frame["y"] = [0.0] * 30 + [1.0] * 30
    for name in ("train", "calibration", "test"):
        response = client.post(
            f"/api/datasets/{task}/partitions",
            files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201, response.text
    submitted = client.post(
        f"/api/bundles/{task}/v1/compile",
        json={
            "estimator": "LogisticRegression",
            "fhe_search_space": {"n_bits_min": 4, "n_bits_max": 4},
        },
    )
    job_id = submitted.json()["job_id"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            break
        time.sleep(0.25)
    assert record["status"] == "completed", record.get("error")
    return {"client": client, "task": task, "version": "v1"}


def test_fidelity_reports_the_circuit_it_recompiled(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/evaluation/{task}/v1/fidelity", json={"partition": "test"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["circuit_provenance"]["recompiled"] is True
    assert body["circuit_provenance"]["calibration_partition"] == "calibration"
    fidelity = body["fidelity"]
    # The report compares the float reference against the simulated circuit, and it states
    # which representations it used.
    assert fidelity.get("mode") in {"simulate", "mixed", None} or "simulate" in str(
        fidelity
    ).lower()
    assert "limitations" in fidelity
    assert fidelity["limitations"]


def test_gates_pass_on_a_healthy_bundle_and_name_their_verdicts(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/gates/{task}/v1/evaluate",
        json={"partition": "test", "min_accuracy": 0.5, "max_bit_width": 32},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    names = [gate["gate"] for gate in body["gates"]]
    assert names == ["bundle_integrity", "bit_width", "fidelity", "predictive", "encrypted_sanity"]
    integrity = body["gates"][0]
    assert integrity["passed"] is True and len(integrity["manifest_digest"]) == 64
    # Encryption was not requested, so the gate is skipped *and* says so rather than
    # pretending a simulation proves cryptographic correctness.
    assert body["gates"][-1]["skipped"] is True
    assert body["mode"] == "simulate"


def test_a_policy_that_the_circuit_cannot_meet_fails_the_named_gate(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/gates/{task}/v1/evaluate",
        json={"partition": "test", "max_bit_width": 4, "min_accuracy": 0.999},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["passed"] is False
    assert "bit_width" in body["failed_gates"]
    assert "predictive" in body["failed_gates"]


def test_global_explanations_come_from_the_simulated_circuit(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/explain/{task}/v1/global",
        json={"partition": "test", "n_repeats": 2, "max_rows": 40},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "simulate"
    assert body["circuit_provenance"]["recompiled"] is True
    assert body["importance"]["rows"], "permutation importance must produce entries"
    assert body["importance"]["mode"] == "simulate"
    assert body["partial_dependence"], "PDP must cover at least one feature"
    assert body["ale"]


def test_sensitivity_rejects_an_unknown_method_before_doing_work(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/explain/{task}/v1/sensitivity", json={"partition": "test", "method": "shapley"}
    )
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "unknown-method"


def test_comparing_a_version_with_itself_is_the_identity(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/evaluation/{task}/compare",
        json={"version_a": "v1", "version_b": "v1", "partition": "test"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision_agreement_between_versions"] == 1.0
    assert body["accuracy_delta_b"] == 0.0


def test_promotion_records_the_architecture_it_checked(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(f"/api/registry/{task}/v1/promote", json={"state": "staging"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == "staging"
    assert body["target"]["arch"]
    assert body["cross_architecture_record_only"] is False

    index = client.get(f"/api/registry/{task}").json()
    assert index["versions"]["v1"]["state"] == "staging"
    assert index["aliases"]["staging"] == "v1"
    assert index["host"]["os"] == body["target"]["os"]


def test_an_unknown_state_is_refused(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(f"/api/registry/{task}/v1/promote", json={"state": "blessed"})
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "unknown-state"


def test_promotion_records_unique_approvers_and_enforces_the_minimum(bundle):
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/registry/{task}/v1/promote",
        json={
            "state": "staging",
            "approvers": ["alice", "bob", "alice", "  "],
            "required_approvals": 2,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["approvers"] == ["alice", "bob"]
    assert body["approvals_recorded"] == 2
    assert body["state"] == "staging"

    refused = client.post(
        f"/api/registry/{task}/v1/promote",
        json={"state": "validated", "approvers": ["alice"], "required_approvals": 2},
    )
    assert refused.status_code == 422
    assert refused.headers["X-Reason"] == "insufficient-approvals"

    registry = client.get(f"/api/registry/{task}").json()
    assert registry["aliases"]["staging"] == "v1"
    assert registry["versions"]["v1"]["state"] == "staging"
    approvals = [
        event
        for event in registry["audit"]
        if event.get("event_type") == "approval" and event.get("state") == "staging"
    ]
    assert {"alice", "bob"} <= {event.get("approver") for event in approvals}


def test_rollback_and_named_alias_events_are_in_the_audit_history(bundle):
    client, task = bundle["client"], bundle["task"]
    created = client.post(
        f"/api/registry/{task}/aliases",
        json={"name": "baseline", "model_version": "v1"},
    )
    assert created.status_code == 200, created.text
    assert created.json()["name"] == "baseline"
    assert created.json()["model_version"] == "v1"

    rolled = client.post(
        f"/api/registry/{task}/rollback",
        json={"state": "staging", "model_version": "v1"},
    )
    assert rolled.status_code == 200, rolled.text
    body = rolled.json()
    assert body["status"] == "rolled_back"
    assert body["state"] == "staging"
    assert body["model_version"] == "v1"

    unknown = client.post(
        f"/api/registry/{task}/rollback", json={"state": "blessed"}
    )
    assert unknown.status_code == 422
    assert unknown.headers["X-Reason"] == "unknown-state"

    deleted = client.delete(f"/api/registry/{task}/aliases/baseline")
    assert deleted.status_code == 200, deleted.text

    registry = client.get(f"/api/registry/{task}").json()
    events = [event.get("event_type") for event in registry["audit"]]
    assert "alias_set" in events
    assert "rollback" in events
    assert "alias_deleted" in events
    assert "baseline" not in registry["named_aliases"]


def test_recompile_registers_a_host_targeted_version(bundle):
    """The arch-mismatch remedy must run in a picklable child process and register a version."""
    client, task = bundle["client"], bundle["task"]
    response = client.post(
        f"/api/registry/{task}/v1/recompile",
        json={"partition": "calibration", "new_version": "v1-recompiled"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["from_version"] == "v1"
    assert body["version"] == "v1-recompiled"
    registry = client.get(f"/api/registry/{task}").json()
    assert body["target"]["arch"] == registry["host"]["arch"]
    assert body["target"]["os"] == registry["host"]["os"]
    assert "v1-recompiled" in registry["versions"]
    assert registry["versions"]["v1-recompiled"]["state"] == "candidate"
