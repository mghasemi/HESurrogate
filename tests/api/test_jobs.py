"""Background jobs: submission, polling, pause/cancel, and the structured log stream.

A job runs on the control plane's thread pool, so the assertions poll for a terminal
state with a bounded wait instead of sleeping a fixed time. The work itself is trivial —
the point under test is the lifecycle bookkeeping, not the search.
"""

from __future__ import annotations

import time
import uuid

import pytest
from starlette.testclient import TestClient

from api import control
from api.jobs import job_manager
from api.main import create_app


def _task(prefix: str = "job-task") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _wait_for(job_id: str, *statuses: str, timeout: float = 10.0) -> dict:
    """Poll the job store until the record reaches one of ``statuses``."""
    deadline = time.monotonic() + timeout
    record = job_manager.get(job_id) or {}
    while time.monotonic() < deadline:
        record = job_manager.get(job_id) or {}
        if record.get("status") in statuses:
            return record
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} stayed {record.get('status')!r}, wanted {statuses}")


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


def test_a_finished_job_is_pollable_and_logged(client):
    task = _task()
    job_id = job_manager.submit(task, "toy", lambda _job: lambda: {"value": 42})
    record = _wait_for(job_id, "completed")
    assert record["result"] == {"value": 42}
    assert record["display_name"]

    listed = client.get("/api/jobs", params={"task_name": task}).json()["jobs"]
    assert [item["job_id"] for item in listed] == [job_id]

    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["status"] == "completed"
    assert detail["kind"] == "toy"

    logs = client.get(f"/api/jobs/{job_id}/logs", params={"level": "INFO"}).json()
    messages = [entry["message"] for entry in logs["entries"]]
    assert any("accepted" in message.lower() for message in messages)
    assert any("completed" in message.lower() for message in messages)
    # The log stream is severity-ordered and bounded, never a raw file dump.
    assert logs["counts"]["INFO"] == len(logs["entries"])


def test_a_failure_is_recorded_not_raised(client):
    task = _task()

    def factory(_job):
        def run():
            raise RuntimeError("the candidate could not be compiled")

        return run

    job_id = job_manager.submit(task, "toy", factory)
    record = _wait_for(job_id, "failed")
    assert "the candidate could not be compiled" in record["error"]
    errors = client.get(f"/api/jobs/{job_id}/logs", params={"level": "ERROR"}).json()
    assert errors["entries"], "a failed job must say why in its own log stream"


def test_pause_stops_at_a_checkpoint_and_cancel_is_terminal(client):
    task = _task()

    def metadata(job_id):
        return {"resume": {"request": {"n": 10}, "checkpoint_job_id": job_id}}

    def factory(_job):
        def run():
            from SKSurrogate.structsearch import SearchStopped

            for _ in range(500):
                if control.stop_requested():
                    raise SearchStopped("stop requested by the test")
                time.sleep(0.01)
            return {"finished": True}

        return run

    paused_id = job_manager.submit(task, "toy", factory, metadata_factory=metadata)
    _wait_for(paused_id, "running")
    assert client.post(f"/api/jobs/{paused_id}/stop", json={"mode": "pause"}).status_code == 200
    paused = _wait_for(paused_id, "paused", "cancelled")
    assert paused["status"] == "paused"
    assert paused["stop"]["mode"] == "pause"
    # A paused job keeps its resume request: that is what resume will replay.
    assert paused["resume"]["request"] == {"n": 10}

    cancelled_id = job_manager.submit(task, "toy", factory, metadata_factory=metadata)
    _wait_for(cancelled_id, "running")
    assert client.post(f"/api/jobs/{cancelled_id}/stop", json={"mode": "cancel"}).status_code == 200
    assert _wait_for(cancelled_id, "cancelled")["status"] == "cancelled"


def test_stopping_an_unknown_job_is_404_and_a_dead_one_is_409(client):
    assert client.post("/api/jobs/no-such-job/stop").status_code == 404
    job_id = job_manager.submit(_task(), "toy", lambda _job: lambda: {"ok": True})
    _wait_for(job_id, "completed")
    response = client.post(f"/api/jobs/{job_id}/stop", json={"mode": "cancel"})
    assert response.status_code == 409
    assert response.json()["error"] == "conflict"


def test_an_unknown_log_level_is_422_with_a_reason(client):
    job_id = job_manager.submit(_task(), "toy", lambda _job: lambda: {"ok": True})
    _wait_for(job_id, "completed")
    response = client.get(f"/api/jobs/{job_id}/logs", params={"level": "LOUD"})
    assert response.status_code == 422
    assert response.headers["X-Reason"] == "unknown-log-level"


def test_the_websocket_stream_closes_on_a_terminal_state(client):
    job_id = job_manager.submit(_task(), "toy", lambda _job: lambda: {"ok": True})
    _wait_for(job_id, "completed")
    with client.websocket_connect(f"/api/jobs/{job_id}/stream") as socket:
        payload = socket.receive_json()
    assert payload["job_id"] == job_id
    assert payload["status"] == "completed"
