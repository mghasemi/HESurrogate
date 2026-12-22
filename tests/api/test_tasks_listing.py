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
