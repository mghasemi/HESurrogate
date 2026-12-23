"""Inspection, verification and export of compiled split bundles (plan §4.2).

A bundle is a directory, not a blob: ``preprocessor.joblib`` (client-side transformer),
``client.zip`` (specs + serialisation), ``server.zip`` (the compiled circuit) and the
schema-v2 manifest with a SHA-256 per artifact. Every route here reads those artifacts and
none of them loads the plaintext model unless a caller explicitly asks for a download.

The download route is the one that decides what leaves the server:

* ``client`` — ``client.zip`` + ``preprocessor.joblib`` + the manifest, zipped. This is
  the only thing a client needs, and it deliberately excludes ``server.zip``: shipping
  weights to clients to satisfy a full-bundle verifier is the wrong trade.
* ``server`` / ``preprocessor`` — one artifact, for an operator placing the circuit on a
  serving host.
* ``all`` — the whole directory, for an offline audit.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from starlette.responses import Response

from hesurrogate.bundle.he_bundle import manifest_path, verify_he_bundle
from hesurrogate.bundle.registry import HEModelRegistry
from hesurrogate.federation.dp import dp_label

from ..config import settings
from ..deps import not_found, resolve_bundle, task_access
from ..safety import contained_path, safe_segment

router = APIRouter(
    prefix="/api/bundles",
    tags=["bundles"],
    dependencies=[Depends(task_access)],
)

#: What each download selection names, in the order it is zipped.
CLIENT_ARTIFACTS = ("client.zip", "preprocessor.joblib")


def _artifacts(document: dict[str, Any]) -> list[dict[str, Any]]:
    """The manifest's artifact records as a list.

    Schema-v2 stores ``artifacts`` as a list of ``{path, role, sha256, bytes}``; a
    hand-written or older manifest may carry a map, which is normalised here.
    """
    records = document.get("artifacts") or []
    if isinstance(records, dict):
        records = [{"path": name, **(value or {})} for name, value in records.items()]
    return [record for record in records if isinstance(record, dict)]


def _registry() -> HEModelRegistry:
    return HEModelRegistry(settings.registry_dir)


def _bundle_dir(task_name: str, version: str) -> Path:
    """The registered directory of one version, or 404."""
    registry = _registry()
    try:
        resolved = registry.resolve_version(safe_segment(task_name, "task name"), version)
    except KeyError as error:
        raise not_found(str(error)) from error
    path = registry.bundle_path(task_name, resolved)
    if not path.is_dir():
        raise not_found(f"bundle directory is missing for {task_name}/{resolved}")
    return path


def _manifest(task_name: str, version: str) -> tuple[Path, dict[str, Any]]:
    path = _bundle_dir(task_name, version)
    manifest = manifest_path(path)
    if not manifest.is_file():
        raise not_found(f"no manifest in {path.name}")
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=409, detail=f"the manifest of {path.name} is unreadable: {error}"
        ) from error
    return path, document


@router.get("/{task_name}")
def list_bundles(task_name: str) -> dict[str, Any]:
    """Every registered version with its state, target hardware and circuit counters.

    Rows carry the manifest's decision fields (state, target, estimator, metrics, FHE
    provenance subset, artifact list) so the bundles table needs one request, plus the
    registry's lifecycle aliases (``latest``/``production``/``named``) and the host
    triple. A broken bundle is a row with an ``integrity_error``, not a 500.
    """
    registry = _registry()
    try:
        versions = registry.versions(safe_segment(task_name, "task name"))
    except KeyError:
        versions = {}
    try:
        aliases = registry.summary(task_name)["aliases"]
        named_aliases = registry.named_aliases(task_name)
    except KeyError:
        aliases = {}
        named_aliases = {}
    rows = []
    for version, entry in sorted(versions.items()):
        row = {"version": version, **entry}
        path = registry.bundle_path(task_name, version)
        if path.is_dir():
            manifest = manifest_path(path)
            if manifest.is_file():
                try:
                    document = json.loads(manifest.read_text(encoding="utf-8"))
                except (OSError, ValueError) as error:
                    row["integrity_error"] = f"manifest unreadable: {error}"
                else:
                    configuration = document.get("configuration") or {}
                    fhe = configuration.get("fhe") or {}
                    row["estimator"] = row.get("estimator") or configuration.get("estimator")
                    row["created_at"] = document.get("created_at") or row.get("created_at")
                    row["metrics"] = configuration.get("metrics")
                    row["fhe"] = {
                        key: fhe.get(key)
                        for key in (
                            "ciphertext_format",
                            "n_bits",
                            "max_integer_bit_width",
                            "programmable_bootstrap_count",
                            "compilation_seconds",
                            "target",
                            "stage_passed",
                        )
                    }
                    row["known_gaps"] = document.get("known_gaps") or []
                    row["artifacts"] = _artifacts(document)
            try:
                row["manifest_digest_now"] = verify_he_bundle(path).get("manifest_digest")
            except Exception as error:  # noqa: BLE001 - a broken bundle is a row, not a 500
                row["integrity_error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
    return {
        "task_name": task_name,
        "versions": rows,
        "host": registry.host_target,
        "aliases": aliases,
        "named_aliases": named_aliases,
    }


@router.get("/{task_name}/{version}/manifest")
def bundle_manifest(task_name: str, version: str) -> dict[str, Any]:
    """The schema-v2 manifest: digests, FHE provenance, calibration fingerprint, target."""
    _, document = _manifest(task_name, version)
    return document


@router.post("/{task_name}/{version}/verify")
def verify_bundle(task_name: str, version: str) -> dict[str, Any]:
    """Fail-closed integrity verification of every artifact against the manifest."""
    path = _bundle_dir(task_name, version)
    try:
        return verify_he_bundle(path)
    except Exception as error:  # noqa: BLE001 - integrity failures are the answer here
        return {
            "verified": False,
            "error": f"{type(error).__name__}: {error}",
            "path": str(path),
            "note": "a failed verification is a 200 with verified=false: the caller asked "
            "for the verdict, not for the bundle",
        }


@router.get("/{task_name}/{version}/run-config")
def run_config(task_name: str, version: str) -> dict[str, Any]:
    """Machine-readable lineage: what the circuit was compiled from, and for what host."""
    path, document = _manifest(task_name, version)
    configuration = document.get("configuration") or {}
    fhe = configuration.get("fhe") or {}
    return {
        "task_name": document.get("task_name") or task_name,
        "version": configuration.get("model_version") or version,
        "path": str(path),
        "schema_version": document.get("schema_version"),
        "manifest_digest": document.get("manifest_digest"),
        "created_at": document.get("created_at"),
        "estimator": configuration.get("estimator"),
        "metrics": configuration.get("metrics"),
        "known_gaps": document.get("known_gaps") or [],
        # Only the fields a deployment decision depends on, not the whole provenance blob.
        "fhe": {
            key: fhe.get(key)
            for key in (
                "ciphertext_format",
                "n_bits",
                "bit_width_params",
                "max_integer_bit_width",
                "programmable_bootstrap_count",
                "key_switch_count",
                "op_counts",
                "complexity",
                "compilation_seconds",
                "target",
                "engine",
                "stage_passed",
                "concrete_ml_version",
                "concrete_python_version",
            )
        },
        "calibration": (document.get("data") or {}).get("calibration")
        or fhe.get("calibration"),
        "dataset_fingerprint": (document.get("data") or {}).get("dataset_fingerprint"),
        "federation": configuration.get("federation"),
        "differential_privacy": dp_label(
            (configuration.get("federation") or {}).get("dp")
            if isinstance(configuration.get("federation"), dict)
            else None
        ),
        "hardware": document.get("hardware"),
        "artifacts": _artifacts(document),
        "api": document.get("api"),
    }


@router.get("/{task_name}/{version}/report.md")
def bundle_report(task_name: str, version: str) -> Response:
    """A concise Markdown report: identity, FHE configuration, metrics, gaps, digests.

    Every number states the mode it came from. A simulated accuracy is not an encrypted
    accuracy, and the report never lets a reader forget which one it is holding.
    """
    path, document = _manifest(task_name, version)
    configuration = document.get("configuration") or {}
    fhe = configuration.get("fhe") or {}
    metrics = configuration.get("metrics") or {}
    target = fhe.get("target") or {}
    lines = [
        f"# Bundle report — `{document.get('task_name') or task_name}` / `{version}`",
        "",
        f"- Path: `{path}`",
        f"- Created: {document.get('created_at')}",
        f"- Estimator: `{configuration.get('estimator')}`",
        f"- Manifest schema: {document.get('schema_version')}",
        f"- Manifest digest: `{document.get('manifest_digest')}`",
        "- Differential privacy: "
        + dp_label(
            (configuration.get("federation") or {}).get("dp")
            if isinstance(configuration.get("federation"), dict)
            else None
        ),
        "",
        "## FHE configuration",
        "",
        f"- Ciphertext format: `{fhe.get('ciphertext_format')}`",
        f"- n_bits: `{fhe.get('n_bits')}` (bit-width parameters: `{fhe.get('bit_width_params')}`)",
        f"- Max integer bit-width: `{fhe.get('max_integer_bit_width')}`",
        f"- Programmable bootstraps: `{fhe.get('programmable_bootstrap_count')}`",
        f"- Compilation seconds: `{fhe.get('compilation_seconds')}`",
        f"- Target: `{target.get('os')}/{target.get('arch')}` device `{target.get('device')}`",
        f"- concrete-ml / concrete-python: `{fhe.get('concrete_ml_version')}` / "
        f"`{fhe.get('concrete_python_version')}`",
        f"- Stage passed: `{fhe.get('stage_passed')}`",
        "",
        "## Metrics",
        "",
        f"- Mode every predictive number below was produced in: **{metrics.get('metrics_mode')}**",
    ]
    for key in ("accuracy_clear", "accuracy_simulated", "label_agreement", "rows_scored"):
        if key in metrics:
            lines.append(f"- {key}: `{metrics[key]}`")
    calibration = (document.get("data") or {}).get("calibration") or {}
    lines += [
        "",
        "## Calibration",
        "",
        f"- Rows: `{calibration.get('n_rows')}`",
        f"- Fingerprint: `{calibration.get('fingerprint')}`",
    ]
    lines += ["", "## Known gaps", ""]
    gaps = document.get("known_gaps") or []
    lines += [f"- {gap}" for gap in gaps] or ["- none recorded"]
    lines += ["", "## Artifacts", ""]
    for record in _artifacts(document):
        lines.append(
            f"- `{record.get('path')}` — sha256 `{record.get('sha256')}` "
            f"({record.get('bytes')} bytes), role: {record.get('role')}"
        )
    lines += [
        "",
        "## How to read this",
        "",
        'A simulated (`fhe="simulate"`) number replays the compiled circuit in the Virtual',
        "Library: it captures quantisation and PBS noise but not a keygen. An encrypted",
        '(`fhe="execute"`) number is a different claim, measured separately by the release',
        "gate. Nothing in this bundle proves cryptographic correctness by itself.",
        "",
    ]
    return Response(content="\n".join(lines), media_type="text/markdown")


@router.get("/{task_name}/{version}/download/{artifact}")
def download(
    task_name: str,
    version: str,
    artifact: Literal[
        "client",
        "server",
        "preprocessor",
        "all",
        "client.zip",
        "server.zip",
        "preprocessor.joblib",
    ],
) -> Response:
    """Download a split artifact (or the client-only package, or the whole bundle)."""
    path = _bundle_dir(task_name, version)
    if artifact == "all":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(path.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(path).as_posix())
        return _zipped(buffer.getvalue(), f"{task_name}-{version}.zip")
    if artifact == "client":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in CLIENT_ARTIFACTS:
                candidate = contained_path(path, name, "", field="artifact")
                if candidate.is_file():
                    archive.write(candidate, name)
            digest = manifest_path(path)
            if digest.is_file():
                archive.write(digest, digest.name)
        return _zipped(buffer.getvalue(), f"{task_name}-{version}-client.zip")

    if artifact in ("client.zip", "server.zip", "preprocessor.joblib"):
        name = artifact
    else:
        name = {"server": "server.zip", "preprocessor": "preprocessor.joblib"}[artifact]
    candidate = contained_path(path, name, "", field="artifact")
    if not candidate.is_file():
        raise not_found(f"{name} is not part of bundle {task_name}/{version}")
    media = (
        "application/zip"
        if name.endswith(".zip")
        else "application/octet-stream"
    )
    return Response(
        content=candidate.read_bytes(),
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


def _zipped(payload: bytes, filename: str) -> Response:
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{task_name}/{version}/summary")
def bundle_summary(task_name: str, version: str) -> dict[str, Any]:
    """The loaded bundle's own summary (schema, metrics, provenance), checksum-verified."""
    bundle = resolve_bundle(task_name, model_version=version, verify=True)
    return bundle.to_dict()
