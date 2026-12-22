"""Task discovery (`GET /api/tasks`) for the Web UI's shared task picker.

The endpoint aggregates the per-task storage layout and job/project records. These tests
write into the session-scoped API home (conftest) with unique names and clean up after.
"""

from __future__ import annotations

import json
import shutil
import uuid

from starlette.testclient import TestClient

from api.config import settings
from api.main import create_app


def test_tasks_are_aggregated_from_storage_and_records():
    client = TestClient(create_app(mount_runtime=False))
    tag = uuid.uuid4().hex[:8]
    dataset_task = f"ui-ds-{tag}"
    registry_task = f"ui-reg-{tag}"
    job_task = f"ui-job-{tag}"
    project_task = f"ui-proj-{tag}"

    dataset_dir = settings.datasets_dir / dataset_task
    registry_dir = settings.registry_dir / registry_task
    job_file = settings.jobs_dir / f"{uuid.uuid4().hex}.json"
    project_file = settings.projects_dir / f"{uuid.uuid4().hex}.json"
    broken_file = settings.jobs_dir / f"{uuid.uuid4().hex}.json"

    try:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        registry_dir.mkdir(parents=True, exist_ok=True)
        job_file.write_text(json.dumps({"task_name": job_task}), encoding="utf-8")
        project_file.write_text(json.dumps({"task_name": project_task}), encoding="utf-8")
        broken_file.write_text("{not json", encoding="utf-8")

        response = client.get("/api/tasks")
        assert response.status_code == 200
        tasks = response.json()["tasks"]
        assert isinstance(tasks, list)
        for name in (dataset_task, registry_task, job_task, project_task):
            assert name in tasks
        assert tasks == sorted(tasks)
    finally:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        shutil.rmtree(registry_dir, ignore_errors=True)
        for path in (job_file, project_file, broken_file):
            path.unlink(missing_ok=True)


def test_unknown_task_is_not_invented():
    client = TestClient(create_app(mount_runtime=False))
    tasks = client.get("/api/tasks").json()["tasks"]
    assert f"no-such-task-{uuid.uuid4().hex}" not in tasks


def test_task_sharing_grants_changes_and_revokes_a_role():
    from api import auth

    client = TestClient(create_app(mount_runtime=False))
    tag = uuid.uuid4().hex[:8]
    task = f"ui-share-{tag}"
    task_dir = settings.datasets_dir / task
    task_dir.mkdir(parents=True, exist_ok=True)
    username = f"share-user-{tag}"
    user = auth.store().create_user(username, "Str0ng!Passw0rd", is_admin=False)
    user_id = int(user["user_id"])
    try:
        listed = client.get(f"/api/tasks/{task}/shares")
        assert listed.status_code == 200, listed.text
        assert listed.json()["shares"] == []

        granted = client.post(
            f"/api/tasks/{task}/shares", json={"username": username, "role": "editor"}
        )
        assert granted.status_code == 200, granted.text
        shares = granted.json()["shares"]
        assert [(item["username"], item["role"]) for item in shares] == [(username, "editor")]

        changed = client.post(
            f"/api/tasks/{task}/shares", json={"username": username, "role": "owner"}
        )
        assert changed.status_code == 200, changed.text
        assert changed.json()["shares"][0]["role"] == "owner"

        missing_user = client.post(
            f"/api/tasks/{task}/shares",
            json={"username": f"no-such-user-{tag}", "role": "viewer"},
        )
        assert missing_user.status_code == 404

        last_owner = client.delete(f"/api/tasks/{task}/shares/{user_id}")
        assert last_owner.status_code == 409
        assert "last owner" in last_owner.json()["detail"]

        changed = client.post(
            f"/api/tasks/{task}/shares", json={"username": username, "role": "editor"}
        )
        assert changed.status_code == 200, changed.text
        removed = client.delete(f"/api/tasks/{task}/shares/{user_id}")
        assert removed.status_code == 200, removed.text
        assert removed.json()["removed"] is True
        assert removed.json()["shares"] == []
    finally:
        shutil.rmtree(task_dir, ignore_errors=True)


def test_global_logs_filter_severity_text_and_keep_all_level_counts():
    from api import logs

    client = TestClient(create_app(mount_runtime=False))
    tag = uuid.uuid4().hex[:8]
    task = f"ui-logs-{tag}"
    task_dir = settings.datasets_dir / task
    task_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex
    job_file = settings.jobs_dir / f"{job_id}.json"
    job = {"job_id": job_id, "task_name": task, "kind": "fhe_compile"}
    try:
        job_file.write_text(
            json.dumps(
                {
                    **job,
                    "status": "completed",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "result": None,
                    "error": None,
                }
            ),
            encoding="utf-8",
        )
        logs.store.append(job, "INFO", "compile started")
        logs.store.append(job, "ERROR", "bit_width overflow in trial 2")

        all_entries = client.get("/api/logs", params={"job_id": job_id})
        assert all_entries.status_code == 200, all_entries.text
        body = all_entries.json()
        assert len(body["entries"]) == 2
        assert body["counts_all"]["INFO"] == 1
        assert body["counts_all"]["ERROR"] == 1

        errors_only = client.get(
            "/api/logs", params={"job_id": job_id, "levels": "ERROR"}
        ).json()
        assert [entry["level"] for entry in errors_only["entries"]] == ["ERROR"]
        assert errors_only["counts_all"]["INFO"] == 1

        text_match = client.get(
            "/api/logs", params={"job_id": job_id, "query": "overflow"}
        ).json()
        assert len(text_match["entries"]) == 1
        assert "overflow" in text_match["entries"][0]["message"]

        bad_level = client.get("/api/logs", params={"job_id": job_id, "level": "LOUD"})
        assert bad_level.status_code == 422
        assert bad_level.headers["X-Reason"] == "unknown-log-level"
    finally:
        logs.store.clear(job_id)
        job_file.unlink(missing_ok=True)
        shutil.rmtree(task_dir, ignore_errors=True)
