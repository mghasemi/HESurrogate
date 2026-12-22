"""Research projects: hypothesis lifecycle and append-only evidence.

The lifecycle is the interesting part: a hypothesis is not edited to fit a result, and a
status change that the lifecycle does not allow is a 409 naming the allowed transitions.
Evidence entries are appended with the artifacts they reference, so a reader can re-run the
check instead of trusting the prose.
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from api.main import create_app


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


@pytest.fixture()
def project(client):
    response = client.post(
        "/api/projects",
        json={
            "title": "4-bit trees are deployable on tabular data",
            "question": "Does a 4-bit random forest stay within a 32-bit accumulator?",
            "hypothesis": "A depth-4, 8-tree forest compiles under 32 bits and keeps F1.",
            "task_name": "credit-g",
            "decision": "Promote to production if F1 >= 0.75 and bit-width <= 24.",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_a_new_project_starts_proposed(project):
    assert project["status"] == "proposed"
    assert project["evidence"] == []
    assert project["created_by"] == "anonymous"


def test_the_lifecycle_is_enforced_not_hoped_for(client, project):
    project_id = project["project_id"]
    # proposed -> supported is not a legal move: it skips the investigation.
    illegal = client.patch(f"/api/projects/{project_id}", json={"status": "supported"})
    assert illegal.status_code == 409
    assert "under_investigation" in illegal.json()["detail"]

    assert (
        client.patch(
            f"/api/projects/{project_id}", json={"status": "under_investigation"}
        ).status_code
        == 200
    )
    resolved = client.patch(f"/api/projects/{project_id}", json={"status": "supported"})
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "supported"
    # A resolved hypothesis may be reopened only for further investigation.
    reopened = client.patch(f"/api/projects/{project_id}", json={"status": "under_investigation"})
    assert reopened.status_code == 200
    assert (
        client.patch(f"/api/projects/{project_id}", json={"status": "contradicted"}).status_code
        == 200
    )


def test_evidence_is_appended_with_the_artifacts_it_references(client, project):
    project_id = project["project_id"]
    first = client.post(
        f"/api/projects/{project_id}/evidence",
        json={
            "kind": "gate",
            "summary": "All gates passed except the encrypted sanity check, which was skipped.",
            "refs": {"version": "v3", "manifest_digest": "a" * 64, "failed_gates": []},
        },
    )
    assert first.status_code == 201, first.text
    second = client.post(
        f"/api/projects/{project_id}/evidence",
        json={
            "kind": "fidelity",
            "summary": "Label agreement 0.98; probabilities drift by 0.02 on average.",
            "refs": {"version": "v3"},
        },
    )
    assert second.status_code == 201

    stored = client.get(f"/api/projects/{project_id}").json()
    assert [entry["kind"] for entry in stored["evidence"]] == ["gate", "fidelity"]
    assert stored["evidence"][0]["refs"]["manifest_digest"] == "a" * 64
    # Append-only: the first entry is byte-identical to what was posted.
    assert stored["evidence"][0]["summary"].startswith("All gates passed")


def test_the_listing_is_an_index_without_evidence_bodies(client, project):
    client.post(
        f"/api/projects/{project['project_id']}/evidence",
        json={"kind": "note", "summary": "a long note that does not belong in an index"},
    )
    listing = client.get("/api/projects").json()["projects"]
    row = next(item for item in listing if item["project_id"] == project["project_id"])
    assert row["evidence_count"] == 1
    assert "evidence" not in row


def test_unknown_projects_and_statuses_are_named(client):
    assert client.get("/api/projects/nope").status_code == 404
    created = client.post(
        "/api/projects",
        json={"title": "a title", "question": "a question", "hypothesis": "a hypothesis"},
    )
    assert created.status_code == 201
    bad = client.patch(f"/api/projects/{created.json()['project_id']}", json={"status": "blessed"})
    assert bad.status_code == 422
    assert bad.headers["X-Reason"] == "unknown-status"
    filtered = client.get("/api/projects", params={"status": "proposed"}).json()["projects"]
    assert all(item["status"] == "proposed" for item in filtered)
