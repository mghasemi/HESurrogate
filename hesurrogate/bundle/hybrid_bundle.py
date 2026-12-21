"""Hybrid bundle: a client model plus per-module, per-shape FHE circuits.

Layout::

    <name>.hybridbundle/
      client_model.pth                          # client-side weights (segments removed)
      <model_name>/<module>/<shape_key>/client.zip   # quantisation/keys specs for a segment
      <model_name>/<module>/<shape_key>/server.zip   # the compiled segment circuit
      <name>.hybridbundle.manifest.json         # schema-v2 manifest, SHA-256 per artifact

The ``<model_name>`` level is what concrete's ``HybridFHEModelServer`` scans; without it the
segments are mistaken for model names.

concrete's ``save_and_clear_private_info`` also writes ``complete_model.pth`` — the model
with **all** weights, server segments included. It is a developer artifact: it must never
travel to a client, so this layer deletes it, records its hash as omitted, and
:func:`verify_hybrid_bundle` refuses a bundle in which it reappears.

Boundary: the client side of a hybrid bundle holds the model; the server side holds only
the designated segments' circuits and (after key upload, P6.2b.2) their keys.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from SKSurrogate.manifest import ExperimentManifest, build_manifest, sha256_file

from hesurrogate.adapters.hybrid import HybridSplitPipeline
from hesurrogate.bundle.he_bundle import target_hardware

__all__ = [
    "CLIENT_MODEL_FILENAME",
    "COMPLETE_MODEL_FILENAME",
    "HYBRID_BUNDLE_SUFFIX",
    "HybridBundleError",
    "HybridHEBundle",
    "hybrid_manifest_path",
    "load_hybrid_client_model",
    "save_hybrid_bundle",
    "verify_hybrid_bundle",
]

#: Directory suffix of a hybrid bundle.
HYBRID_BUNDLE_SUFFIX = ".hybridbundle"

#: Client-side weights, renamed from concrete's ``model.pth``.
CLIENT_MODEL_FILENAME = "client_model.pth"

#: Full-weight artifact concrete writes; deleted from every bundle.
COMPLETE_MODEL_FILENAME = "complete_model.pth"


class HybridBundleError(ValueError):
    """A hybrid bundle is incomplete, tampered with, or carries full model weights."""


@dataclass
class HybridHEBundle:
    """A compiled :class:`HybridSplitPipeline` plus what a reader needs to trust it.

    Args:
        pipeline: A compiled hybrid pipeline.
        task_name: Registry/task name (defaults to the model name).
        metrics: Validation metrics, stored verbatim with their mode decided by caller.
        known_gaps: Limitations a reader must see.
        model_version: Version string (a uuid4 hex when omitted at save time).
        created_at: ISO timestamp; set on save when omitted.
    """

    pipeline: HybridSplitPipeline
    task_name: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    known_gaps: list[str] = field(default_factory=list)
    model_version: str | None = None
    created_at: str | None = None
    via_mlir: bool = True

    @property
    def module_names(self) -> list[str]:
        """Names of the submodules executed in FHE."""
        return list(self.pipeline.module_names)

    # --------------------------------------------------------------------- save
    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write the bundle directory atomically.

        Raises:
            HybridBundleError: When the pipeline is not compiled, or the path exists and
                ``overwrite`` is false.
        """
        destination = Path(path)
        if not self.pipeline.is_compiled:
            raise HybridBundleError(
                "HybridHEBundle.save needs compiled remote modules: call pipeline.compile(X) "
                "first. A bundle without segment circuits is not deployable."
            )
        if destination.exists() and not overwrite:
            raise HybridBundleError(
                f"{destination} already exists; pass overwrite=True to replace it"
            )

        staging = destination.with_name(f"{destination.name}.tmp-{uuid.uuid4().hex}")
        staging.mkdir(parents=True)
        try:
            # The export clears private circuit info from the live pipeline, so the
            # profiles must be captured first (otherwise the manifest records nothing).
            profiles = self.pipeline.circuit_profiles()
            export = staging / ".export"
            export.mkdir()
            self.pipeline.save_and_clear_private_info(export, via_mlir=self.via_mlir)

            complete_record = None
            complete = export / COMPLETE_MODEL_FILENAME
            if complete.is_file():
                complete_record = {
                    "omitted": True,
                    "sha256": sha256_file(complete),
                    "bytes": complete.stat().st_size,
                    "reason": (
                        "concrete writes the full model here; shipping it would hand a "
                        "client the server segments' weights"
                    ),
                }
                complete.unlink()
            client_model = export / "model.pth"
            if not client_model.is_file():
                raise HybridBundleError(
                    "concrete's export produced no model.pth; cannot identify the client model"
                )
            client_model.replace(staging / CLIENT_MODEL_FILENAME)
            # Concrete's server resolves ``model_dir/<model_name>/<module>/<shape>/``;
            # the model-name level must exist or the segments look like models.
            model_root = staging / self.pipeline.model_name
            model_root.mkdir()
            for child in export.iterdir():
                shutil.move(str(child), str(model_root / child.name))
            export.rmdir()
            if (staging / COMPLETE_MODEL_FILENAME).exists():  # pragma: no cover - defensive
                raise HybridBundleError(
                    f"{COMPLETE_MODEL_FILENAME} survived the export; refusing to package it"
                )

            artifacts = _artifacts(staging)
            manifest = self._manifest(artifacts, complete_record, profiles)
            sidecar = hybrid_manifest_path(destination)
            (staging / sidecar.name).write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            if destination.exists():
                shutil.rmtree(destination)
            os.replace(str(staging), str(destination))
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return destination

    def _manifest(
        self,
        artifacts: list[dict[str, Any]],
        complete_record: dict[str, Any] | None,
        profiles: dict[str, dict[str, dict[str, Any]]],
    ) -> dict[str, Any]:
        version = self.model_version or uuid.uuid4().hex
        created = self.created_at or datetime.now(timezone.utc).isoformat()
        self.model_version = version
        self.created_at = created
        gaps = list(self.known_gaps)
        gaps.append(
            "hybrid structure: only the designated modules run in FHE; the rest of the "
            "model executes client-side in plaintext."
        )
        gaps.append(
            "the client holds the model weights and the private key; the server holds the "
            "designated segments' weights and circuits."
        )
        target = target_hardware()
        gaps.append(
            f"segment circuits are compiled for {target['os']}/{target['arch']} "
            f"({target['device']}) and are not portable across architectures."
        )
        manifest = build_manifest(
            task_name=self.task_name or self.pipeline.model_name,
            data={
                "dataset_fingerprint": None,
                "calibration": {"fingerprint": None, "n_rows": None},
            },
            preprocessing=[f"hybrid:{name}" for name in self.module_names],
            configuration={
                "structure": "hybrid",
                "estimator": type(self.pipeline.model).__name__,
                "model_name": self.pipeline.model_name,
                "modules": self.module_names,
                "model_version": version,
                "metrics": self.metrics,
                "fhe": {
                    "engine": "concrete-ml",
                    "target": target,
                    "compile_params": dict(self.pipeline.compile_params_),
                    "module_profiles": profiles,
                    "complete_model": complete_record,
                },
            },
            evaluation_protocol={"kind": "hybrid", "rows": None, "encrypted": False},
            seeds={"torch_manual_seed": None},
            artifacts=artifacts,
            known_gaps=gaps,
            extra={"created_at": created},
        )
        payload = manifest.to_dict()
        payload["configuration"]["model_version"] = version
        return payload

    def to_dict(self) -> dict[str, Any]:
        """Summary of what this bundle would write (without writing it)."""
        return {
            "task_name": self.task_name or self.pipeline.model_name,
            "model_version": self.model_version,
            "structure": "hybrid",
            "modules": self.module_names,
            "profiles": self.pipeline.circuit_profiles(),
            "known_gaps": list(self.known_gaps),
        }


def _role(relative: str) -> str:
    if relative == CLIENT_MODEL_FILENAME:
        return "client_model"
    if relative.endswith("client.zip"):
        return "client_spec"
    if relative.endswith("server.zip"):
        return "server_circuit"
    return "support"


def _artifacts(directory: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name.endswith(".manifest.json"):
            continue
        relative = str(path.relative_to(directory))
        artifacts.append(
            {
                "path": relative,
                "role": _role(relative),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return artifacts


def hybrid_manifest_path(directory: str | Path) -> Path:
    """The manifest path for a hybrid bundle directory."""
    directory = Path(directory)
    exact = directory / f"{directory.name}.manifest.json"
    if exact.is_file() or not directory.is_dir():
        return exact
    candidates = sorted(directory.glob("*.hybridbundle.manifest.json")) or sorted(
        directory.glob("*.manifest.json")
    )
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise HybridBundleError(
            f"{directory} holds several manifests ({[item.name for item in candidates]})"
        )
    return exact


def verify_hybrid_bundle(path: str | Path) -> dict[str, Any]:
    """Verify every checksum, the manifest digest, and the absence of full weights.

    Raises:
        HybridBundleError: On a missing/tampered artifact, a manifest-digest mismatch, a
            missing client model, or a forbidden ``complete_model.pth``.
    """
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"hybrid bundle not found: {directory}")
    forbidden = directory / COMPLETE_MODEL_FILENAME
    if forbidden.exists():
        raise HybridBundleError(
            f"{forbidden.name} is present in {directory}: that file holds the full model, "
            "including the server segments' weights, and must never be shipped"
        )
    sidecar = hybrid_manifest_path(directory)
    if not sidecar.is_file():
        raise HybridBundleError(f"refusing to load {directory}: no manifest at {sidecar.name}")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    if (payload.get("configuration") or {}).get("structure") != "hybrid":
        raise HybridBundleError(f"{sidecar.name} is not a hybrid manifest")
    artifacts = payload.get("artifacts") or []
    if not artifacts:
        raise HybridBundleError(f"{sidecar.name} records no artifact checksums")
    if not (directory / CLIENT_MODEL_FILENAME).is_file():
        raise HybridBundleError(f"client model missing: {CLIENT_MODEL_FILENAME}")

    checks: list[dict[str, Any]] = []
    for entry in artifacts:
        target = directory / entry["path"]
        if not target.is_file():
            raise HybridBundleError(f"artifact missing: {entry['path']}")
        actual = sha256_file(target)
        if actual != entry["sha256"]:
            raise HybridBundleError(
                f"checksum mismatch for {entry['path']}: manifest records {entry['sha256']}, "
                f"file hashes to {actual}"
            )
        checks.append({"path": entry["path"], "sha256": actual, "bytes": target.stat().st_size})

    recorded_digest = payload.get("manifest_digest")
    if recorded_digest:
        recomputed = ExperimentManifest.from_dict(payload).digest()
        if recomputed != recorded_digest:
            raise HybridBundleError(
                f"manifest digest mismatch: recorded {recorded_digest}, recomputed {recomputed}"
            )
    configuration = payload.get("configuration") or {}
    fhe = configuration.get("fhe") or {}
    return {
        "verified": True,
        "structure": "hybrid",
        "path": str(directory),
        "artifacts": checks,
        "manifest_digest": recorded_digest,
        "target": fhe.get("target"),
        "modules": configuration.get("modules"),
        "model_version": configuration.get("model_version"),
        "complete_model": fhe.get("complete_model"),
    }


def load_hybrid_client_model(
    path: str | Path,
    model: Any,
    *,
    verify: bool = True,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load ``client_model.pth`` into the caller's model, inside a hybrid wrapper.

    Concrete's export saves the state dict of the model **after** substituting a
    ``RemoteModule`` placeholder for each designated segment, so the remote segments'
    weights are absent by design. A plain ``model.load_state_dict`` therefore fails with
    missing keys; the state dict only matches once the model is wrapped by
    ``HybridFHEModel`` (which performs the substitution). That also means the client can
    run the non-remote parts but cannot execute a remote segment on its own — not even in
    ``fhe="disable"`` — so every full forward needs the hybrid runtime.

    Args:
        path: Hybrid bundle directory.
        model: The client's ``torch.nn.Module`` with the same architecture. It is
            **mutated**: designated submodules are replaced by ``RemoteModule``
            placeholders, exactly as concrete does at compile time.
        verify: Verify the bundle first (default; fail closed).
        map_location: Passed to ``torch.load``.

    Returns:
        ``{"hybrid", "model", "modules", "model_name", "model_version", "target"}``;
        ``model`` is ``hybrid.model``.

    Raises:
        HybridBundleError: On a failed verification or a state-dict mismatch.
    """
    directory = Path(path)
    verdict = verify_hybrid_bundle(directory) if verify else {}
    sidecar = hybrid_manifest_path(directory)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    configuration = payload.get("configuration") or {}
    modules = list(configuration.get("modules") or [])
    if not modules:
        raise HybridBundleError("the bundle manifest lists no hybrid modules")
    model_name = str(configuration.get("model_name") or "model")

    from concrete.ml.torch.hybrid_model import HybridFHEModel

    if hasattr(model, "eval"):
        model.eval()
    # Wrapping performs the RemoteModule substitution the saved state dict assumes.
    hybrid = HybridFHEModel(model, modules, server_remote_address=None, model_name=model_name)

    import torch

    state_path = directory / CLIENT_MODEL_FILENAME
    try:
        state = torch.load(state_path, map_location=map_location, weights_only=True)
    except TypeError:  # pragma: no cover - torch without weights_only
        state = torch.load(state_path, map_location=map_location)
    if not isinstance(state, dict):
        raise HybridBundleError(
            f"{state_path.name} does not hold a state dict (got {type(state).__name__})"
        )
    remote_prefixes = tuple(f"{name}.private_module." for name in modules)
    try:
        missing, unexpected = hybrid.model.load_state_dict(state, strict=False)
    except RuntimeError as error:
        raise HybridBundleError(
            f"client model does not match the saved state dict: {error}"
        ) from error
    unexpected = [key for key in unexpected if not key.endswith("num_batches_tracked")]
    if unexpected:
        raise HybridBundleError(
            f"client model does not match the saved state dict: unexpected keys {unexpected}"
        )
    unexpected_missing = [key for key in missing if not key.startswith(remote_prefixes)]
    if unexpected_missing:
        raise HybridBundleError(
            "client model does not match the saved state dict: missing keys "
            f"{unexpected_missing} (only the remote segments' placeholder weights may be "
            "absent; they are server-side by design)"
        )
    hybrid.model.eval()
    return {
        "hybrid": hybrid,
        "model": hybrid.model,
        "modules": modules,
        "model_name": model_name,
        "model_version": configuration.get("model_version"),
        "target": verdict.get("target"),
    }


def save_hybrid_bundle(
    bundle: HybridHEBundle, path: str | Path, *, overwrite: bool = False
) -> Path:
    """Write ``bundle`` to ``path`` (see :meth:`HybridHEBundle.save`)."""
    if not isinstance(bundle, HybridHEBundle):
        raise TypeError("bundle must be a HybridHEBundle")
    return bundle.save(path, overwrite=overwrite)