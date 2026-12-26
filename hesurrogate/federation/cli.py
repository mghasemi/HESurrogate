"""``hesurrogate-client`` — client-side CLI for fetching specs, keygen and inference.

Side of the FHE boundary: **client**. Every subcommand wraps
:class:`hesurrogate.runtime.client.HEModelClient`: the private key is generated and kept
in the client's key directory, plaintext features are encrypted here, and responses are
decrypted here. The only things that leave the machine are the public evaluation key and
serialized ciphertexts. Nothing here imports ``concrete`` or ``torch`` until a key
operation needs the backend, and the CLI never prints private key material or API keys.

Auth: ``HESURROGATE_API_KEY`` in the environment or ``--api-key-file FILE``; the key is
only sent as the ``X-API-Key`` header.

Examples::

    hesurrogate-client fetch-specs --api http://localhost:8013 --task toy-classifier \\
        --ref production --out /tmp/he-client-specs
    hesurrogate-client keygen --specs /tmp/he-client-specs
    hesurrogate-client upload-key --api http://localhost:8013 --task toy-classifier \\
        --ref production --specs /tmp/he-client-specs --key-uid-out /tmp/key-uid.json
    hesurrogate-client encrypt --specs /tmp/he-client-specs --csv rows.csv \\
        --out rows.hepayloads
    hesurrogate-client predict --api http://localhost:8013 --task toy-classifier \\
        --ref production --specs /tmp/he-client-specs --csv rows.csv --out out.csv \\
        --key-uid <uid> --proba
    hesurrogate-client status --specs /tmp/he-client-specs
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hesurrogate.runtime.client import (
    ClientError,
    FeatureSchemaError,
    HEModelClient,
    HEPayloadsError,
    KeygenSeedError,
    KeyStorageError,
)

__all__ = ["CliError", "build_parser", "main"]

DEFAULT_TIMEOUT = 600.0
MAX_CLIENT_SPECS_BYTES = 512 * 1024 * 1024
_ALLOWED_SPECS_MEMBERS = {"client.zip", "preprocessor.joblib", "manifest.json", "README.txt"}
_REQUIRED_SPECS_MEMBERS = {"client.zip", "preprocessor.joblib", "manifest.json"}


class CliError(RuntimeError):
    """A user-facing CLI refusal (bad arguments, HTTP error, unsafe archive)."""


def _auth_headers(api_key_file: str | None) -> dict[str, str]:
    """Build the API auth header from the env or a key file; never log the value."""
    value: str | None = os.environ.get("HESURROGATE_API_KEY")
    if value is None and api_key_file:
        path = Path(api_key_file)
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise CliError(f"could not read API key file {path}: {error}") from error
    return {"X-API-Key": value} if value else {}


def _request(
    method: str,
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), {key: value for key, value in response.headers.items()}
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            raw = error.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                detail = str(parsed.get("detail", raw)) if isinstance(parsed, dict) else raw
            except json.JSONDecodeError:
                detail = raw
        except Exception:  # pragma: no cover - diagnostics only
            detail = ""
        detail = detail.strip()[:1000]
        suffix = f": {detail}" if detail else ""
        raise CliError(f"{method} {url} failed with HTTP {error.code}{suffix}") from error
    except urllib.error.URLError as error:
        raise CliError(f"{method} {url} failed: {error.reason}") from error


def _encode_multipart(
    fields: Sequence[tuple[str, str]],
    files: Sequence[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    """Encode a multipart/form-data body with stdlib only."""
    boundary = "----hesurrogate-" + uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        parts.append(str(value).encode("utf-8"))
        parts.append(b"\r\n")
    for name, filename, payload, content_type in files:
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'
            ).encode()
        )
        parts.append(bytes(payload))
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _open_client(specs: str | Path, **kwargs: Any) -> HEModelClient:
    directory = Path(specs)
    if not directory.is_dir():
        raise CliError(
            f"specs directory {directory} does not exist; run fetch-specs first"
        )
    return HEModelClient(directory, **kwargs)


def _read_csv(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise CliError(f"CSV file {source} does not exist")
    try:
        frame = pd.read_csv(source)
    except Exception as error:
        raise CliError(f"could not read CSV {source}: {error}") from error
    if len(frame) < 1:
        raise CliError(f"CSV {source} has no rows")
    return frame


def _extract_client_specs(data: bytes, out: str | Path) -> Path:
    """Validate and safely unpack the client-only archive (allow-list, no traversal)."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise CliError(f"client-specs response is not a valid zip archive: {error}") from error
    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise CliError("client-specs archive contains duplicate member names")
        unexpected = sorted(set(names) - _ALLOWED_SPECS_MEMBERS)
        if unexpected:
            raise CliError(
                "client-specs archive contains unexpected members: "
                + ", ".join(repr(name) for name in unexpected)
            )
        missing = sorted(_REQUIRED_SPECS_MEMBERS - set(names))
        if missing:
            raise CliError(
                "client-specs archive is missing required members: " + ", ".join(missing)
            )
        declared = sum(info.file_size for info in infos)
        if declared > MAX_CLIENT_SPECS_BYTES:
            raise CliError(
                f"client-specs archive declares {declared} bytes; "
                f"the limit is {MAX_CLIENT_SPECS_BYTES}"
            )
        if any(info.is_dir() for info in infos):
            raise CliError("client-specs archive must contain flat files only")
        target = Path(out)
        if target.exists():
            if not target.is_dir():
                raise CliError(f"--out {target} exists and is not a directory")
            if any(target.iterdir()):
                raise CliError(
                    f"--out {target} exists and is not empty; choose a fresh directory"
                )
            target.rmdir()
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
        try:
            for name in names:
                try:
                    payload = archive.read(name)
                except (zipfile.BadZipFile, OSError) as error:
                    raise CliError(f"corrupt client-specs member {name!r}: {error}") from error
                (staging / name).write_bytes(payload)
            os.replace(staging, target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return target


# ------------------------------------------------------------------ subcommands
def cmd_fetch_specs(args: argparse.Namespace) -> None:
    base = args.api.rstrip("/")
    url = (
        f"{base}/api/models/{urllib.parse.quote(args.task, safe='')}/"
        f"{urllib.parse.quote(args.ref, safe='')}/client-specs"
    )
    data, headers = _request("GET", url, headers=_auth_headers(args.api_key_file))
    directory = _extract_client_specs(data, args.out)
    print(
        json.dumps(
            {
                "specs_dir": str(directory),
                "bytes": len(data),
                "model_version": headers.get("X-Model-Version"),
            },
            indent=2,
        )
    )


def cmd_keygen(args: argparse.Namespace) -> None:
    client = _open_client(args.specs, key_storage=args.key_storage)
    existed = client.key_set_id is not None
    key_dir = client.generate_keys(force=args.force)
    print(
        json.dumps(
            {
                "key_dir": str(key_dir),
                "key_set_id": client.key_set_id,
                "task_name": client.task_name,
                "model_version": client.model_version,
                "generated": bool(args.force or not existed),
                "reused": bool(not args.force and existed),
                "key_storage": args.key_storage,
            },
            indent=2,
        )
    )


def cmd_upload_key(args: argparse.Namespace) -> None:
    client = _open_client(args.specs)
    if client.key_set_id is None:
        raise CliError(
            "no key set for this specs directory: run `hesurrogate-client keygen "
            f"--specs {args.specs}` first"
        )
    evaluation_keys = client.evaluation_keys()
    if not evaluation_keys:
        raise CliError("the client produced empty evaluation keys; run keygen again")
    base = args.api.rstrip("/")
    url = (
        f"{base}/api/keys/{urllib.parse.quote(args.task, safe='')}/"
        f"{urllib.parse.quote(args.ref, safe='')}"
    )
    headers = {**_auth_headers(args.api_key_file), "Content-Type": "application/octet-stream"}
    raw, _response_headers = _request("POST", url, data=evaluation_keys, headers=headers)
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CliError(f"upload-key response was not JSON: {error}") from error
    key_uid = record.get("key_uid")
    if not key_uid:
        raise CliError(f"upload-key response has no key_uid: {record!r}")
    out = Path(args.key_uid_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "key_uid": key_uid,
        "task": args.task,
        "ref": args.ref,
        "model_version": record.get("model_version"),
        "key_set_id": client.key_set_id,
        "bytes": record.get("bytes", len(evaluation_keys)),
        "sha256": record.get("sha256"),
        "created_at": record.get("created_at"),
    }
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "key_uid": key_uid,
                "model_version": record.get("model_version"),
                "bytes": len(evaluation_keys),
                "key_uid_out": str(out),
            },
            indent=2,
        )
    )


def _drift_logger(path: str | None):
    """Return an ``on_drift`` hook appending JSON lines to ``path`` (local only)."""
    if not path:
        return None
    target = Path(path)

    def log_drift(report: dict[str, Any]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report, sort_keys=True) + "\n")

    return log_drift


def _add_guardrail_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input-guard",
        choices=["off", "warn", "reject"],
        default="off",
        help="opt-in pre-encryption calibration-range validation (default: off)",
    )
    parser.add_argument(
        "--drift-threshold",
        type=float,
        default=0.25,
        help="PSI value above which a feature is flagged in local drift reports (default: 0.25)",
    )
    parser.add_argument(
        "--drift-log",
        default=None,
        metavar="FILE.jsonl",
        help="append client-side PSI drift reports as JSON lines (never sent to the server)",
    )


def cmd_encrypt(args: argparse.Namespace) -> None:
    frame = _read_csv(args.csv)
    client = _open_client(
        args.specs,
        input_guard=args.input_guard,
        drift_threshold=args.drift_threshold,
        on_drift=_drift_logger(args.drift_log),
    )
    if client.key_set_id is None:
        raise CliError(
            "no key set for this specs directory: run `hesurrogate-client keygen "
            f"--specs {args.specs}` first"
        )
    meta = client.write_hepayloads(frame, args.out)
    print(
        json.dumps(
            {
                "out": meta["path"],
                "row_count": meta["row_count"],
                "schema_sha256": meta["schema_sha256"],
                "key_set_id": meta["key_set_id"],
                "task_name": meta["task_name"],
                "model_version": meta["model_version"],
                "created_at": meta["created_at"],
                "input_guard": args.input_guard,
                "drift_log": args.drift_log,
            },
            indent=2,
        )
    )


def _make_send(args: argparse.Namespace):
    base = args.api.rstrip("/")
    url = (
        f"{base}/api/inference/{urllib.parse.quote(args.task, safe='')}/"
        f"{urllib.parse.quote(args.ref, safe='')}/predict-fhe"
    )
    headers = _auth_headers(args.api_key_file)

    def send(request: Any) -> bytes:
        files = [
            (
                "payloads",
                f"row-{index:06d}.bin",
                payload,
                "application/octet-stream",
            )
            for index, payload in enumerate(request.payloads)
        ]
        fields: list[tuple[str, str]] = []
        if args.key_uid:
            fields.append(("key_uid", args.key_uid))
        else:
            files.append(
                (
                    "evaluation_keys",
                    "evaluation_keys.bin",
                    request.evaluation_keys,
                    "application/octet-stream",
                )
            )
        body, content_type = _encode_multipart(fields, files)
        response, _response_headers = _request(
            "POST",
            url,
            data=body,
            headers={**headers, "Content-Type": content_type},
        )
        return response

    return send


def cmd_predict(args: argparse.Namespace) -> None:
    frame = _read_csv(args.csv)
    client = _open_client(
        args.specs,
        input_guard=args.input_guard,
        drift_threshold=args.drift_threshold,
        on_drift=_drift_logger(args.drift_log),
    )
    if client.key_set_id is None:
        raise CliError(
            "no key set for this specs directory: run `hesurrogate-client keygen "
            f"--specs {args.specs}` first"
        )
    send = _make_send(args)
    output = frame.copy()
    if args.proba:
        if client.task != "classifier":
            raise CliError("--proba is only valid for classifier bundles")
        probabilities = client.predict_batch(
            frame, send, chunk_size=args.chunk_size, proba=True
        )
        classes = (
            client.classes
            if client.classes is not None
            else list(range(probabilities.shape[1]))
        )
        if len(classes) != probabilities.shape[1]:
            raise CliError(
                f"{len(classes)} class labels but the circuit returned "
                f"{probabilities.shape[1]} outputs"
            )
        output["prediction"] = np.asarray(classes)[np.argmax(probabilities, axis=1)]
        for index, label in enumerate(classes):
            output[f"proba_{label}"] = probabilities[:, index]
        mode = "predict-fhe+proba"
    else:
        output["prediction"] = client.predict_batch(
            frame, send, chunk_size=args.chunk_size
        )
        mode = "predict-fhe"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out, index=False)
    print(
        json.dumps(
            {
                "out": str(out),
                "rows": int(len(frame)),
                "mode": mode,
                "task_name": client.task_name,
                "model_version": client.model_version,
                "key_uid": args.key_uid,
                "input_guard": args.input_guard,
                "drift_log": args.drift_log,
            },
            indent=2,
        )
    )


def cmd_status(args: argparse.Namespace) -> None:
    client = _open_client(args.specs)
    payload = {
        "specs_dir": str(client.bundle_dir),
        "schema_sha256": client.schema_sha256,
        **client.health(),
    }
    print(json.dumps(payload, indent=2))


# --------------------------------------------------------------------- parser
def _add_auth(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--api-key-file",
        default=None,
        help="file whose first line is the API key (default: HESURROGATE_API_KEY env var)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hesurrogate-client",
        description=(
            "Client-side CLI for HESurrogate FHE bundles: fetch client specs, generate "
            "keys locally, upload the public evaluation key, encrypt a CSV dataset, run "
            "encrypted inference and decrypt the response. The private key and plaintext "
            "features never leave this machine."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    fetch = subcommands.add_parser(
        "fetch-specs", help="download and unpack the client-only specs archive"
    )
    fetch.add_argument("--api", required=True, help="control plane base URL")
    fetch.add_argument("--task", required=True)
    fetch.add_argument("--ref", required=True, help="version id or alias (e.g. production)")
    fetch.add_argument("--out", required=True, help="directory to unpack the specs into")
    _add_auth(fetch)
    fetch.set_defaults(func=cmd_fetch_specs)

    keygen = subcommands.add_parser(
        "keygen", help="generate the client key pair locally (private key stays here)"
    )
    keygen.add_argument("--specs", required=True, help="unpacked specs / bundle directory")
    keygen.add_argument(
        "--force", action="store_true", help="regenerate even if a key set already exists"
    )
    keygen.add_argument(
        "--key-storage",
        choices=["encrypted", "plaintext"],
        default="encrypted",
        help="local key persistence: AES-GCM envelope (default) or plaintext (dev only)",
    )
    keygen.set_defaults(func=cmd_keygen)

    upload = subcommands.add_parser(
        "upload-key", help="upload ONLY the public evaluation key and record its key_uid"
    )
    upload.add_argument("--api", required=True)
    upload.add_argument("--task", required=True)
    upload.add_argument("--ref", required=True)
    upload.add_argument("--specs", required=True, help="directory holding the key set")
    upload.add_argument("--key-uid-out", required=True, help="JSON file to record key_uid")
    _add_auth(upload)
    upload.set_defaults(func=cmd_upload_key)

    encrypt = subcommands.add_parser(
        "encrypt", help="encrypt a CSV dataset into a ciphertext-only .hepayloads archive"
    )
    encrypt.add_argument("--specs", required=True)
    encrypt.add_argument("--csv", required=True, metavar="FILE")
    encrypt.add_argument("--out", required=True, metavar="FILE.hepayloads")
    _add_guardrail_options(encrypt)
    encrypt.set_defaults(func=cmd_encrypt)

    predict = subcommands.add_parser(
        "predict", help="encrypt a CSV, POST ciphertexts, decrypt and write a CSV"
    )
    predict.add_argument("--api", required=True)
    predict.add_argument("--task", required=True)
    predict.add_argument("--ref", required=True)
    predict.add_argument("--specs", required=True)
    predict.add_argument("--csv", required=True, metavar="FILE")
    predict.add_argument("--out", required=True, metavar="OUT.csv")
    predict.add_argument(
        "--key-uid",
        default=None,
        help="use a registered key_uid instead of sending inline evaluation keys",
    )
    predict.add_argument(
        "--proba",
        action="store_true",
        help="classifier only: add proba_<class> columns alongside the label",
    )
    predict.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="rows per encrypted request (default: client max_rows)",
    )
    _add_guardrail_options(predict)
    _add_auth(predict)
    predict.set_defaults(func=cmd_predict)

    status = subcommands.add_parser(
        "status", help="show local bundle/schema health without touching key material"
    )
    status.add_argument("--specs", required=True)
    status.set_defaults(func=cmd_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``hesurrogate-client`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (
        CliError,
        ClientError,
        FeatureSchemaError,
        HEPayloadsError,
        KeyStorageError,
        KeygenSeedError,
        OSError,
        ValueError,
    ) as error:
        print(f"hesurrogate-client: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
