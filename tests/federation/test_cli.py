"""F4.1: ``hesurrogate-client`` CLI wiring, auth, archives and output safety."""

from __future__ import annotations

import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tomllib

from hesurrogate.federation import cli


def _specs_zip(members: dict[str, bytes] | None = None) -> bytes:
    payloads = {
        "client.zip": b"CLIENT-ZIP",
        "preprocessor.joblib": b"JOBLIB",
        "manifest.json": b"{}",
        "README.txt": b"readme",
    }
    if members:
        payloads.update(members)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.fixture()
def local_server():
    recorded: list[dict] = []
    state: dict = {"respond": None}

    class Handler(BaseHTTPRequestHandler):
        def _handle(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            record = {
                "method": self.command,
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": body,
            }
            recorded.append(record)
            status, headers, payload = state["respond"](record)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = _handle
        do_POST = _handle

        def log_message(self, *args):  # noqa: D102
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield SimpleNamespace(
        base=f"http://127.0.0.1:{server.server_address[1]}",
        recorded=recorded,
        respond=lambda fn: state.__setitem__("respond", fn),
    )
    server.shutdown()
    server.server_close()


def _fake_client(monkeypatch, *, key_set_id="ks-1", task="classifier"):
    """Replace cli.HEModelClient with a concrete-free stub; return the instance list."""
    created: list = []

    class FakeClient:
        def __init__(self, directory, **kwargs):
            self.bundle_dir = Path(directory)
            self.kwargs = kwargs
            self.key_set_id = key_set_id
            self.task = task
            self.classes = [0, 1]
            self.task_name = "toy-task"
            self.model_version = "v1"
            self.n_features = 4
            self.feature_names = None
            self.schema_sha256 = "a" * 64
            self.max_rows = 512
            self.calls: list = []
            self.evaluation_keys_bytes = b"EVAL-KEY-BYTES"
            self.private_key = "PRIVATE-KEY-DO-NOT-PRINT"
            self.labels = np.array([0, 1, 1])
            self.probas = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9]])
            created.append(self)

        def health(self):
            self.calls.append("health")
            return {
                "task_name": self.task_name,
                "model_version": self.model_version,
                "task": self.task,
                "classes": self.classes,
                "n_features": self.n_features,
                "feature_names": self.feature_names,
                "client_specs_sha256": "b" * 64,
                "has_keys": self.key_set_id is not None,
                "mode": "client",
            }

        def generate_keys(self, *, force: bool = False):
            self.calls.append(("generate_keys", force))
            self.key_set_id = "ks-1"
            return self.bundle_dir.parent / "keys"

        def evaluation_keys(self):
            self.calls.append("evaluation_keys")
            return self.evaluation_keys_bytes

        def write_hepayloads(self, X, path, *, created_at=None):
            self.calls.append(("write_hepayloads", list(X.columns), len(X), str(path)))
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(b"FAKE-CONTAINER")
            return {
                "path": str(path),
                "schema_version": "1",
                "schema_sha256": self.schema_sha256,
                "key_set_id": self.key_set_id,
                "row_count": len(X),
                "created_at": created_at or "2026-12-23T00:00:00+00:00",
                "task_name": self.task_name,
                "model_version": self.model_version,
            }

        def predict_batch(self, X, send, *, chunk_size=None, proba=False):
            self.calls.append(("predict_batch", len(X), chunk_size, proba))
            if proba and self.task != "classifier":
                raise cli.ClientError("proba=True needs a classifier bundle")

            class Request:
                payloads = (b"CT-ROW-0", b"CT-ROW-1")
                evaluation_keys = b"EVAL-KEY-BYTES"
                n_rows = len(X)

            response = send(Request())
            assert response == b"FRAMED-RESPONSE"
            if proba:
                return self.probas[: len(X)]
            if self.task == "classifier":
                return self.labels[: len(X)]
            return np.arange(len(X), dtype=float)

    monkeypatch.setattr(cli, "HEModelClient", FakeClient)
    return created


def _csv(tmp_path: Path, rows: int = 3) -> Path:
    frame = pd.DataFrame(
        {
            "f0": [111.222333 + index for index in range(rows)],
            "f1": [0.0] * rows,
            "f2": [1.0] * rows,
            "f3": [2.0] * rows,
        }
    )
    path = tmp_path / "rows.csv"
    frame.to_csv(path, index=False)
    return path


def test_parser_help_and_console_script_entry_point(capsys):
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"]["hesurrogate-client"] == (
        "hesurrogate.federation.cli:main"
    )
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "fetch-specs",
        "keygen",
        "upload-key",
        "encrypt",
        "predict",
        "status",
    ):
        assert command in help_text
    with pytest.raises(SystemExit) as missing:
        cli.main([])
    assert missing.value.code == 2


def test_status_reads_health_without_touching_keys(tmp_path, monkeypatch, capsys):
    specs = tmp_path / "specs"
    specs.mkdir()
    created = _fake_client(monkeypatch)
    assert cli.main(["status", "--specs", str(specs)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["task_name"] == "toy-task"
    assert output["schema_sha256"] == "a" * 64
    assert output["mode"] == "client"
    assert output["specs_dir"] == str(specs)
    assert created[0].calls == ["health"]
    assert "PRIVATE-KEY" not in capsys.readouterr().out

    missing = cli.main(["status", "--specs", str(tmp_path / "missing")])
    assert missing == 1
    assert "fetch-specs" in capsys.readouterr().err


def test_fetch_specs_downloads_extracts_and_refuses_unsafe_archives(
    local_server, tmp_path, monkeypatch, capsys
):
    specs_archive = _specs_zip()
    local_server.respond(
        lambda record: (
            200,
            {"Content-Type": "application/zip", "X-Model-Version": "v1"},
            specs_archive,
        )
    )
    monkeypatch.setenv("HESURROGATE_API_KEY", "env-secret")
    out = tmp_path / "client-specs"
    code = cli.main(
        [
            "fetch-specs",
            "--api",
            local_server.base,
            "--task",
            "toy-task",
            "--ref",
            "production",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "client.zip").read_bytes() == b"CLIENT-ZIP"
    assert (out / "preprocessor.joblib").read_bytes() == b"JOBLIB"
    assert (out / "manifest.json").read_bytes() == b"{}"
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["model_version"] == "v1"
    assert summary["specs_dir"] == str(out)
    assert "env-secret" not in captured.out + captured.err
    record = local_server.recorded[-1]
    assert record["method"] == "GET"
    assert record["path"] == "/api/models/toy-task/production/client-specs"
    assert record["headers"]["x-api-key"] == "env-secret"

    # Existing non-empty target is refused, not overwritten.
    second = cli.main(
        [
            "fetch-specs",
            "--api",
            local_server.base,
            "--task",
            "toy-task",
            "--ref",
            "production",
            "--out",
            str(out),
        ]
    )
    assert second == 1
    assert "not empty" in capsys.readouterr().err

    # --api-key-file works when the env var is absent.
    monkeypatch.delenv("HESURROGATE_API_KEY", raising=False)
    key_file = tmp_path / "api.key"
    key_file.write_text("file-secret\n")
    other_out = tmp_path / "client-specs-2"
    assert (
        cli.main(
            [
                "fetch-specs",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--out",
                str(other_out),
                "--api-key-file",
                str(key_file),
            ]
        )
        == 0
    )
    assert local_server.recorded[-1]["headers"]["x-api-key"] == "file-secret"
    assert "file-secret" not in "".join(capsys.readouterr())

    # Unexpected / traversal member is refused and nothing escapes the target.
    unsafe = _specs_zip({"../evil.txt": b"escape"})
    local_server.respond(lambda record: (200, {"Content-Type": "application/zip"}, unsafe))
    evil_out = tmp_path / "evil-specs"
    assert (
        cli.main(
            [
                "fetch-specs",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--out",
                str(evil_out),
            ]
        )
        == 1
    )
    assert "unexpected members" in capsys.readouterr().err
    assert not (tmp_path / "evil.txt").exists()
    assert not evil_out.exists()

    # Missing required member.
    partial_buffer = io.BytesIO()
    with zipfile.ZipFile(partial_buffer, "w") as archive:
        archive.writestr("client.zip", b"CLIENT-ZIP")
    partial = partial_buffer.getvalue()
    local_server.respond(lambda record: (200, {"Content-Type": "application/zip"}, partial))
    assert (
        cli.main(
            [
                "fetch-specs",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--out",
                str(tmp_path / "partial"),
            ]
        )
        == 1
    )
    assert "missing required members" in capsys.readouterr().err

    # HTTP error surfaces the detail without the API key.
    local_server.respond(
        lambda record: (
            500,
            {"Content-Type": "application/json"},
            json.dumps({"detail": "server exploded"}).encode(),
        )
    )
    assert (
        cli.main(
            [
                "fetch-specs",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--out",
                str(tmp_path / "error-target"),
                "--api-key-file",
                str(key_file),
            ]
        )
        == 1
    )
    error_text = capsys.readouterr().err
    assert "HTTP 500" in error_text and "server exploded" in error_text
    assert "file-secret" not in error_text


def test_keygen_reports_generation_versus_reuse(tmp_path, monkeypatch, capsys):
    specs = tmp_path / "specs"
    specs.mkdir()
    created = _fake_client(monkeypatch, key_set_id=None)
    assert cli.main(["keygen", "--specs", str(specs)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["generated"] is True and first["reused"] is False
    assert created[0].calls == [("generate_keys", False)]

    assert cli.main(["keygen", "--specs", str(specs), "--force"]) == 0
    forced = json.loads(capsys.readouterr().out)
    assert forced["generated"] is True and forced["reused"] is False
    assert created[1].calls == [("generate_keys", True)]

    _fake_client(monkeypatch, key_set_id="ks-1")
    assert cli.main(["keygen", "--specs", str(specs)]) == 0
    reused = json.loads(capsys.readouterr().out)
    assert reused["generated"] is False and reused["reused"] is True


def test_cli_keygen_passes_key_storage_choice(tmp_path, monkeypatch, capsys):
    specs = tmp_path / "specs"
    specs.mkdir()
    created = _fake_client(monkeypatch, key_set_id=None)
    assert (
        cli.main(
            ["keygen", "--specs", str(specs), "--key-storage", "plaintext"]
        )
        == 0
    )
    assert created[0].kwargs["key_storage"] == "plaintext"
    summary = json.loads(capsys.readouterr().out)
    assert summary["key_storage"] == "plaintext"
    assert summary["generated"] is True


def test_upload_key_posts_only_public_evaluation_keys_and_records_uid(
    local_server, tmp_path, monkeypatch, capsys
):
    specs = tmp_path / "specs"
    specs.mkdir()
    _fake_client(monkeypatch)
    local_server.respond(
        lambda record: (
            201,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "key_uid": "uid-abc",
                    "model_version": "v1",
                    "bytes": 14,
                    "sha256": "c" * 64,
                    "created_at": "2026-12-23T00:00:00+00:00",
                }
            ).encode(),
        )
    )
    monkeypatch.setenv("HESURROGATE_API_KEY", "secret-token")
    uid_file = tmp_path / "key-uid.json"
    code = cli.main(
        [
            "upload-key",
            "--api",
            local_server.base,
            "--task",
            "toy-task",
            "--ref",
            "production",
            "--specs",
            str(specs),
            "--key-uid-out",
            str(uid_file),
        ]
    )
    assert code == 0
    record = local_server.recorded[-1]
    assert record["method"] == "POST"
    assert record["path"] == "/api/keys/toy-task/production"
    assert record["headers"]["content-type"] == "application/octet-stream"
    assert record["headers"]["x-api-key"] == "secret-token"
    assert record["body"] == b"EVAL-KEY-BYTES"
    assert b"PRIVATE-KEY" not in record["body"]
    saved = json.loads(uid_file.read_text(encoding="utf-8"))
    assert saved["key_uid"] == "uid-abc"
    assert saved["model_version"] == "v1"
    assert saved["key_set_id"] == "ks-1"
    assert saved["task"] == "toy-task" and saved["ref"] == "production"
    captured = capsys.readouterr()
    assert "uid-abc" in captured.out
    assert "PRIVATE-KEY" not in captured.out + captured.err
    assert "secret-token" not in captured.out + captured.err
    assert "EVAL-KEY-BYTES" not in captured.out + captured.err

    _fake_client(monkeypatch, key_set_id=None)
    before = len(local_server.recorded)
    assert (
        cli.main(
            [
                "upload-key",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--specs",
                str(specs),
                "--key-uid-out",
                str(uid_file),
            ]
        )
        == 1
    )
    assert "keygen" in capsys.readouterr().err
    assert len(local_server.recorded) == before


def test_encrypt_writes_hepayloads_and_refuses_missing_keys(tmp_path, monkeypatch, capsys):
    specs = tmp_path / "specs"
    specs.mkdir()
    rows = _csv(tmp_path)
    out = tmp_path / "out" / "rows.hepayloads"
    created = _fake_client(monkeypatch)
    assert (
        cli.main(
            [
                "encrypt",
                "--specs",
                str(specs),
                "--csv",
                str(rows),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert out.read_bytes() == b"FAKE-CONTAINER"
    call = created[0].calls[0]
    assert call[0] == "write_hepayloads"
    assert call[1] == ["f0", "f1", "f2", "f3"]
    assert call[2] == 3 and call[3] == str(out)
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["row_count"] == 3
    assert summary["out"] == str(out)
    assert summary["input_guard"] == "off"
    assert "111.222333" not in captured.out + captured.err

    _fake_client(monkeypatch, key_set_id=None)
    assert (
        cli.main(
            [
                "encrypt",
                "--specs",
                str(specs),
                "--csv",
                str(rows),
                "--out",
                str(tmp_path / "nope.hepayloads"),
            ]
        )
        == 1
    )
    assert "keygen" in capsys.readouterr().err

    assert (
        cli.main(
            [
                "encrypt",
                "--specs",
                str(specs),
                "--csv",
                str(tmp_path / "missing.csv"),
                "--out",
                str(tmp_path / "x.hepayloads"),
            ]
        )
        == 1
    )
    assert "does not exist" in capsys.readouterr().err


def test_cli_passes_guardrails_and_writes_local_drift_jsonl(tmp_path, monkeypatch, capsys):
    specs = tmp_path / "specs"
    specs.mkdir()
    rows = _csv(tmp_path)
    out = tmp_path / "rows.hepayloads"
    drift_log = tmp_path / "drift" / "events.jsonl"
    created = _fake_client(monkeypatch)
    code = cli.main(
        [
            "encrypt",
            "--specs",
            str(specs),
            "--csv",
            str(rows),
            "--out",
            str(out),
            "--input-guard",
            "reject",
            "--drift-threshold",
            "0.15",
            "--drift-log",
            str(drift_log),
        ]
    )
    assert code == 0
    kwargs = created[0].kwargs
    assert kwargs["input_guard"] == "reject"
    assert kwargs["drift_threshold"] == 0.15
    hook = kwargs["on_drift"]
    assert callable(hook)
    hook({"event": "drift", "method": "psi", "flagged": True, "scopes": {"client": {}}})
    lines = drift_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["flagged"] is True
    summary = json.loads(capsys.readouterr().out)
    assert summary["input_guard"] == "reject"
    assert summary["drift_log"] == str(drift_log)


def test_cli_predict_passes_guardrail_flags(tmp_path, monkeypatch, capsys, local_server):
    specs = tmp_path / "specs"
    specs.mkdir()
    rows = _csv(tmp_path)
    created = _fake_client(monkeypatch)
    local_server.respond(
        lambda record: (200, {"Content-Type": "application/octet-stream"}, b"FRAMED-RESPONSE")
    )
    code = cli.main(
        [
            "predict",
            "--api",
            local_server.base,
            "--task",
            "toy-task",
            "--ref",
            "production",
            "--specs",
            str(specs),
            "--csv",
            str(rows),
            "--out",
            str(tmp_path / "out.csv"),
            "--input-guard",
            "warn",
            "--drift-threshold",
            "0.1",
        ]
    )
    assert code == 0
    kwargs = created[0].kwargs
    assert kwargs["input_guard"] == "warn"
    assert kwargs["drift_threshold"] == 0.1
    assert kwargs["on_drift"] is None


def test_predict_labels_and_proba_with_transport_fields(
    local_server, tmp_path, monkeypatch, capsys
):
    specs = tmp_path / "specs"
    specs.mkdir()
    rows = _csv(tmp_path)
    created = _fake_client(monkeypatch)
    local_server.respond(
        lambda record: (200, {"Content-Type": "application/octet-stream"}, b"FRAMED-RESPONSE")
    )
    monkeypatch.setenv("HESURROGATE_API_KEY", "secret-token")
    out = tmp_path / "out.csv"
    code = cli.main(
        [
            "predict",
            "--api",
            local_server.base,
            "--task",
            "toy-task",
            "--ref",
            "production",
            "--specs",
            str(specs),
            "--csv",
            str(rows),
            "--out",
            str(out),
            "--key-uid",
            "uid-abc",
            "--chunk-size",
            "2",
        ]
    )
    assert code == 0
    record = local_server.recorded[-1]
    assert record["method"] == "POST"
    assert record["path"] == "/api/inference/toy-task/production/predict-fhe"
    assert record["headers"]["x-api-key"] == "secret-token"
    assert b'name="key_uid"' in record["body"]
    assert b"uid-abc" in record["body"]
    assert b'name="payloads"' in record["body"]
    assert b'name="evaluation_keys"' not in record["body"]
    assert b"111.222333" not in record["body"]
    assert b"EVAL-KEY-BYTES" not in record["body"]

    result = pd.read_csv(out)
    assert list(result.columns) == ["f0", "f1", "f2", "f3", "prediction"]
    assert list(result["prediction"]) == [0, 1, 1]
    assert created[-1].calls[-1] == ("predict_batch", 3, 2, False)
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["rows"] == 3 and summary["mode"] == "predict-fhe"
    assert summary["key_uid"] == "uid-abc"
    assert "111.222333" not in captured.out + captured.err
    assert "secret-token" not in captured.out + captured.err

    # Without --key-uid the client sends inline evaluation keys instead.
    out_inline = tmp_path / "inline.csv"
    assert (
        cli.main(
            [
                "predict",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--specs",
                str(specs),
                "--csv",
                str(rows),
                "--out",
                str(out_inline),
            ]
        )
        == 0
    )
    inline_body = local_server.recorded[-1]["body"]
    assert b'name="evaluation_keys"' in inline_body
    assert b"EVAL-KEY-BYTES" in inline_body
    assert b'name="key_uid"' not in inline_body
    assert json.loads(capsys.readouterr().out)["key_uid"] is None

    # --proba adds proba_<class> columns next to the label.
    out_proba = tmp_path / "proba.csv"
    assert (
        cli.main(
            [
                "predict",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--specs",
                str(specs),
                "--csv",
                str(rows),
                "--out",
                str(out_proba),
                "--key-uid",
                "uid-abc",
                "--proba",
            ]
        )
        == 0
    )
    proba_frame = pd.read_csv(out_proba)
    assert list(proba_frame.columns) == [
        "f0",
        "f1",
        "f2",
        "f3",
        "prediction",
        "proba_0",
        "proba_1",
    ]
    assert list(proba_frame["prediction"]) == [0, 1, 1]
    np.testing.assert_allclose(
        proba_frame["proba_0"].to_numpy(), [0.9, 0.2, 0.1], atol=1e-12
    )
    assert created[-1].calls[-1] == ("predict_batch", 3, None, True)
    assert json.loads(capsys.readouterr().out)["mode"] == "predict-fhe+proba"

    # --proba on a regressor is refused before any transport call.
    _fake_client(monkeypatch, task="regressor")
    call_count = len(local_server.recorded)
    out_bad = tmp_path / "bad.csv"
    assert (
        cli.main(
            [
                "predict",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--specs",
                str(specs),
                "--csv",
                str(rows),
                "--out",
                str(out_bad),
                "--proba",
            ]
        )
        == 1
    )
    assert "classifier" in capsys.readouterr().err
    assert not out_bad.exists()
    assert len(local_server.recorded) == call_count

    # HTTP 400 detail is surfaced without secrets.
    local_server.respond(
        lambda record: (
            400,
            {"Content-Type": "application/json"},
            json.dumps({"detail": "plaintext refused by design"}).encode(),
        )
    )
    assert (
        cli.main(
            [
                "predict",
                "--api",
                local_server.base,
                "--task",
                "toy-task",
                "--ref",
                "production",
                "--specs",
                str(specs),
                "--csv",
                str(rows),
                "--out",
                str(tmp_path / "err.csv"),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "HTTP 400" in err and "plaintext refused by design" in err
    assert "secret-token" not in err
