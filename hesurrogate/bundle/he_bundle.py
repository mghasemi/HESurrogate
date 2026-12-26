"""`HEModelBundle` — the split, verifiable FHE artifact (plan §2 Phase 4.1–4.3).

A single-file ``joblib`` bundle cannot represent an FHE deployment: the client and server
receive *different* artifacts, produced by ``FHEModelDev.save()``, and the circuit inside
``server.zip`` is machine code for one architecture. So a bundle is a **directory**:

```
<name>.hebundle/
├── preprocessor.joblib        fitted client_preprocessor + the input feature schema
├── quantized_model.joblib     the fitted, quantised terminal estimator's state
├── client.zip                 client.specs.json + serialized_processing.json
├── server.zip                 the compiled circuit (linux/amd64 here)
└── <name>.hebundle.manifest.json    schema-v2 manifest: per-artifact SHA-256 + provenance
```

Why the bundle also stores the quantised model
----------------------------------------------
§4.4 asks for an "automated re-compilation hook from the saved quantized model + calibration
fingerprint". That hook is only honest if the quantised model is actually saved: a compiled
``concrete.fhe.Circuit`` holds ctypes pointers and cannot be pickled (measured:
``ValueError: ctypes objects containing pointers cannot be pickled``), and the circuit's
weights live in ``server.zip`` as lowered machine code, not as anything re-compilable. So the
bundle stores the terminal estimator's fitted state (quantisers, quantised weights, ONNX
graph, post-processing parameters — ~2 KB for a logistic regression), and re-compilation on
another architecture rebuilds the estimator from that state. This artifact never crosses the
FHE boundary: it is development-side provenance, like the preprocessor.

The manifest is **inside** the directory, unlike SKSurrogate's sidecar-beside-the-file. A
directory bundle must be self-contained: moving or copying it has to move its checksums too,
or the first thing a consumer does is lose the ability to verify it.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import uuid
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
from SKSurrogate.manifest import ExperimentManifest, build_manifest, sha256_file

from hesurrogate.backends import get_backend
from hesurrogate.compiler.stage import FHECompilerStage, StageResult
from hesurrogate.core.objective import circuit_profile
from hesurrogate.core.split import SplitFHEPipeline

__all__ = [
    "HEModelBundle",
    "HEBundleIntegrityError",
    "HEBundleState",
    "save_he_bundle",
    "load_he_bundle",
    "verify_he_bundle",
    "fhe_provenance",
    "target_hardware",
    "BUNDLE_FORMAT_VERSION",
    "verify_federation_block",
]

#: Layout version of the directory bundle.
BUNDLE_FORMAT_VERSION = 1

#: Artifact name -> role, in the order they appear in the manifest.
ARTIFACT_ROLES = {
    "preprocessor.joblib": "client-preprocessor+feature-schema",
    "quantized_model.joblib": "server-estimator-state (re-compilation source)",
    "client.zip": "client-cryptographic-and-quantisation-specs",
    "server.zip": "server-compiled-circuit",
}

#: Estimator state keys that must never be persisted: they hold a live circuit.
_LIVE_CIRCUIT_KEYS = ("fhe_circuit_", "_is_compiled")


class HEBundleIntegrityError(ValueError):
    """Raised when a bundle's bytes do not match the checksums recorded beside them."""


class HEBundleState(ValueError):
    """Raised when a bundle cannot be created from the object it was given."""


def target_hardware(device: str = "cpu") -> dict[str, str]:
    """The architecture a compiled ``server.zip`` is valid for.

    Recorded in every manifest and enforced by :class:`HEModelRegistry` on promotion: the
    circuit is machine code, so an arm64 host cannot execute an amd64 ``server.zip``.
    """
    return {
        "os": platform.system().lower(),
        "arch": platform.machine(),
        "device": device,
        "python": platform.python_version(),
        "concrete_python": _package_version("concrete-python"),
    }


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:  # pragma: no cover - environment dependent
        return None


def fhe_provenance(pipeline: SplitFHEPipeline, stage: StageResult | None = None) -> dict[str, Any]:
    """Every FHE fact a reader needs to interpret the two zips, as JSON-safe data.

    Reads the *pipeline's own* state (compiled params, calibration fingerprint, circuit
    profile) rather than a configuration object, so the record cannot disagree with the
    artifact it describes.
    """
    summary = pipeline.fhe_summary()
    profile = circuit_profile(pipeline)
    estimator = pipeline.fhe_estimator
    provenance: dict[str, Any] = {
        "engine": "concrete-ml",
        "concrete_ml_version": summary.get("concrete_ml_version"),
        "concrete_python_version": summary.get("concrete_python_version"),
        "estimator": summary.get("estimator"),
        "estimator_role": summary.get("estimator_role"),
        # Only JSON-native parameters are kept; anything else is recorded as its repr so
        # the manifest never silently drops a knob that was set.
        "estimator_params": {
            key: _scalar(value) for key, value in estimator.get_params(deep=False).items()
        },
        "bit_width_params": summary.get("bit_width_params"),
        "n_bits": summary.get("n_bits"),
        "compile_params": summary.get("compile_params", {}),
        "ciphertext_format": summary.get("ciphertext_format", "concrete"),
        "max_integer_bit_width": profile.get("max_integer_bit_width"),
        "programmable_bootstrap_count": profile.get("programmable_bootstrap_count"),
        "key_switch_count": profile.get("key_switch_count"),
        "complexity": profile.get("complexity"),
        "op_counts": profile.get("op_counts"),
        "calibration": {
            "fingerprint": summary.get("calibration_fingerprint"),
            "n_rows": summary.get("calibration_n_rows"),
        },
        "target": target_hardware(),
        "verification": None if stage is None or stage.verification is None
        else stage.verification.to_dict(),
        "stage_passed": None if stage is None else stage.passed,
    }
    if stage is not None:
        provenance["calibration"].update(stage.calibration.to_dict())
        provenance["compilation_seconds"] = stage.compilation.seconds
        provenance["artifact_capture"] = stage.compilation.artifact_files
    return provenance


def _scalar(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


def _getattr(obj: Any, name: str) -> Any:
    """A JSON-safe attribute read (``None`` when absent or not serializable)."""
    return _scalar(getattr(obj, name, None))


@dataclass
class HEModelBundle:
    """A fitted, compiled split pipeline plus everything needed to trust and reload it.

    Args:
        pipeline: A **fitted and compiled** :class:`SplitFHEPipeline`.
        task_name: Registry/task name; defaults to the estimator class name.
        metrics: Validation metrics, stored verbatim (the caller decides which mode they
            came from — those numbers are not re-derived here).
        stage: The Phase 3 :class:`StageResult`, whose calibration and verification reports
            become manifest provenance.
        schema: Feature schema; derived from the pipeline when omitted.
        dataset_fingerprint: Fingerprint of the training data, when the caller has one.
        known_gaps: Honest limitations a reader must see (the plan's wording: what this
            artifact does *not* prove).
        manifest_extra: Extra top-level manifest keys, for callers that already have a
            schema-v2 block.
        federation: Optional federation provenance block recorded as
            ``configuration.federation`` (plan F2.3): strategy, party ids + import hashes,
            schema/preprocessor digests, DP block and timestamps. Informational and immutable
            once sealed; :func:`verify_federation_block` checks its structure.
        model_version: Version string; a uuid4 hex when omitted.
    """

    pipeline: SplitFHEPipeline
    task_name: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    stage: StageResult | None = None
    schema: dict[str, Any] | None = None
    dataset_fingerprint: str | None = None
    known_gaps: list[str] = field(default_factory=list)
    manifest_extra: dict[str, Any] = field(default_factory=dict)
    federation: dict[str, Any] | None = None
    model_version: str | None = None
    created_at: str | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def estimator_name(self) -> str:
        """Class name of the server-side terminal estimator."""
        return type(self.pipeline.fhe_estimator).__name__

    @property
    def feature_schema(self) -> dict[str, Any]:
        """The client-side feature schema (what the server never sees).

        ``task`` and ``classes`` travel with the schema because the client SDK needs
        them to turn decrypted probabilities into labels without loading anything the
        server owns. They are metadata, never features.
        """
        profile = getattr(self.pipeline, "calibration_profile_", None)
        if self.schema is not None:
            out = dict(self.schema)
            if profile is not None:
                out["calibration_profile"] = profile
            elif "calibration_profile" not in out:
                out["calibration_profile"] = None
            return out
        names = getattr(self.pipeline, "client_feature_names_", None)
        estimator = self.pipeline.fhe_estimator
        task = getattr(estimator, "_estimator_type", None)
        if task not in ("classifier", "regressor"):
            task = "classifier" if hasattr(estimator, "predict_proba") else "regressor"
        classes = None
        if task == "classifier":
            labels = getattr(estimator, "classes_", None)
            if labels is not None:
                import numpy as np  # local: keeps this module's import surface light

                classes = np.asarray(labels).tolist()
        return {
            "client_feature_names": None if names is None else [str(name) for name in names],
            "n_features_client": int(getattr(self.pipeline, "n_features_client_", 0)),
            "n_features_transformed": int(getattr(self.pipeline, "n_features_transformed_", 0)),
            "task": task,
            "classes": classes,
            "calibration_profile": profile,
        }

    def provenance(self) -> dict[str, Any]:
        """The ``configuration["fhe"]`` block the manifest records (JSON-safe)."""
        return fhe_provenance(self.pipeline, self.stage)

    # --------------------------------------------------------------------- save
    def save(
        self, path: str | Path, *, overwrite: bool = False, rust_export: bool = False
    ) -> Path:
        """Write the bundle directory atomically and return its path.

        The directory is assembled under ``<path>.tmp-<uuid>`` and moved into place with
        ``os.replace``, so a crash mid-write never leaves a half-bundle that looks loadable.

        Args:
            path: Destination directory (``<name>.hebundle``).
            overwrite: Replace an existing destination. The write itself is atomic; the
                decision to replace is the caller's.
            rust_export: Also generate a Rust crate under ``rust/`` (plan §7.1), with
                per-file SHA-256s recorded in the manifest. ``server.zip`` is already an
                MLIR export — see :mod:`hesurrogate.bundle.rust_export`.

        Raises:
            HEBundleState: when the pipeline is not fitted/compiled, is compiled for the
                TFHE-rs radix format (no supported execution path on this stack), or the
                path exists (and ``overwrite`` is false).
        """
        destination = Path(path)
        if not self.pipeline.is_compiled:
            raise HEBundleState(
                "HEModelBundle.save needs a compiled circuit: run the Phase 3 stage "
                "(FHECompilerStage.run) first. A bundle without server.zip is not a "
                "deployable artifact, only a fitted model."
            )
        ciphertext_format = self.pipeline.fhe_summary().get("ciphertext_format", "concrete")
        if ciphertext_format != "concrete":
            raise HEBundleState(
                "refusing to bundle a circuit compiled for "
                f"ciphertext_format={ciphertext_format!r}: on concrete-python 2.10 a "
                "radix-format circuit cannot be simulated, scored or executed "
                "(import_value panics in concrete-cpu; see hesurrogate.adapters.tfhers). "
                "Recompile with ciphertext_format='concrete'."
            )
        if destination.exists() and not overwrite:
            raise HEBundleState(
                f"{destination} already exists; pass overwrite=True to replace it "
                "(the write itself is atomic, the decision to replace is the caller's)."
            )

        staging = destination.with_name(f"{destination.name}.tmp-{uuid.uuid4().hex}")
        staging.mkdir(parents=True)
        try:
            joblib.dump(
                {"preprocessor": self.pipeline.client_preprocessor, "schema": self.feature_schema},
                staging / "preprocessor.joblib",
            )
            joblib.dump(self._quantized_model_record(), staging / "quantized_model.joblib")

            export = staging / ".export"
            export.mkdir()
            artifacts_written = get_backend("concrete-ml").save_estimator_artifacts(
                self.pipeline.fhe_estimator, export
            )
            for name in ("client.zip", "server.zip"):
                shutil.move(str(artifacts_written[name]), str(staging / name))
            shutil.rmtree(export)

            artifacts = [
                {
                    "path": name,
                    "role": role,
                    "sha256": sha256_file(staging / name),
                    "bytes": (staging / name).stat().st_size,
                }
                for name, role in ARTIFACT_ROLES.items()
            ]
            rust_record = None
            if rust_export:
                from hesurrogate.bundle.rust_export import export_rust_crate

                # Written against the *staged* server.zip, then moved with the directory, so
                # the recorded SHA-256 is of the bytes that ship.
                rust_record = export_rust_crate(
                    staging / "server.zip",
                    staging / "rust",
                    crate_name=str(self.task_name or self.estimator_name).replace(".", "_"),
                )
            manifest = self._manifest(artifacts, rust_export=rust_record)
            sidecar = staging / _manifest_filename(destination.name)
            sidecar.write_text(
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

    def _quantized_model_record(self) -> dict[str, Any]:
        """The terminal estimator's fitted state, minus the live circuit.

        ``cloudpickle`` rather than ``pickle``: concrete-ml's tree models keep their
        ONNX→numpy inference as a *local lambda* (``_tree_inference``), and ``pickle``
        refuses lambdas ("it's not found as ...<locals>.<lambda>"). Serialising by value is
        what makes the re-compilation hook faithful — measured on a fitted depth-3 tree and
        a logistic regression: plaintext predictions identical, and the recompiled circuit
        reproduces the original's simulated predictions exactly.

        Adapters declare extra state that cannot be persisted (e.g. an ONNX Runtime
        session); it is dropped and named in ``dropped_state`` so a reader sees what was
        lost — the adapter rebuilds those objects lazily.
        """
        import cloudpickle

        estimator = self.pipeline.fhe_estimator
        excluded = set(_LIVE_CIRCUIT_KEYS) | set(getattr(estimator, "_bundle_state_excludes", ()))
        state = {
            key: value for key, value in estimator.__dict__.items() if key not in excluded
        }
        dropped = sorted(key for key in estimator.__dict__ if key in excluded)
        cls = type(estimator)
        return {
            "class_path": f"{cls.__module__}.{cls.__qualname__}",
            "step_name": self.pipeline.fhe_estimator_name,
            "serializer": "cloudpickle",
            "state": cloudpickle.dumps(state),
            "dropped_state": dropped,
        }

    def _manifest(
        self, artifacts: list[dict[str, Any]], rust_export: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        gaps = list(self.known_gaps)
        target = target_hardware()
        gaps.append(
            f"server.zip is compiled for {target['os']}/{target['arch']} "
            f"({target['device']}); it is not portable to another architecture."
        )
        fhe = self.provenance()
        if rust_export is not None:
            fhe["rust_export"] = rust_export
            gaps.append(
                "the Rust crate under rust/ is not built by the generator: concrete-macro "
                "re-compiles server.zip at build time, and `cargo build` needs nightly "
                "Rust (or RUSTC_BOOTSTRAP=1), OpenSSL headers and crates.io access — see "
                "rust/README.md; the crate's server.zip copy normalises "
                "composition_rules.json null -> [] (recorded in known_adaptations)."
            )
        if self.stage is not None and self.stage.verification is None:
            gaps.append(
                "the post-compilation verification gate did not run for this bundle: "
                "simulate-vs-execute agreement is unmeasured."
            )
        elif self.stage is not None and not self.stage.verification.encrypted:
            gaps.append(
                "verification compared plaintext against simulation only; no encrypted "
                "execution was run for this bundle."
            )
        manifest = build_manifest(
            task_name=self.task_name or self.estimator_name,
            data={
                "dataset_fingerprint": self.dataset_fingerprint,
                "calibration": {
                    "fingerprint": getattr(self.pipeline, "calibration_fingerprint_", None),
                    "n_rows": getattr(self.pipeline, "calibration_n_rows_", None),
                },
            },
            preprocessing=[name for name, _ in self.pipeline.steps[:-1]]
            + [f"{self.pipeline.fhe_estimator_name}:{self.estimator_name}"],
            configuration={
                "estimator": self.estimator_name,
                "estimator_step": self.pipeline.fhe_estimator_name,
                # The client SDK and the serving runtime address a bundle by
                # (task_name, model_version); the version has to live in the manifest,
                # not only in the registry index.
                "model_version": self.model_version,
                "metrics": self.metrics,
                "fhe": fhe,
                "bundle_format_version": BUNDLE_FORMAT_VERSION,
                **({"federation": self.federation} if self.federation is not None else {}),
            },
            evaluation_protocol=(
                {}
                if self.stage is None
                else {
                    "calibration_rows": self.stage.calibration.n_rows,
                    "verification": (
                        None
                        if self.stage.verification is None
                        else {
                            "rows": self.stage.verification.n_rows,
                            "encrypted": self.stage.verification.encrypted,
                            "passed": self.stage.verification.passed,
                        }
                    ),
                }
            ),
            seeds={"estimator_random_state": _getattr(self.pipeline.fhe_estimator, "random_state")},
            artifacts=artifacts,
            known_gaps=gaps,
            extra=self.manifest_extra or None,
        )
        return manifest.to_dict()

    # --------------------------------------------------------- re-compilation
    def recompile(
        self, X_calibration: Any, *, stage: FHECompilerStage | None = None
    ) -> HEModelBundle:
        """Rebuild the circuit on this host from the saved quantised model.

        This is the §4.4 hook: a ``server.zip`` compiled on amd64 cannot be executed on arm64,
        and the circuit cannot be ported — it has to be recompiled from the quantised model
        plus a calibration inputset with the same coverage. Called on a *loaded* bundle (whose
        pipeline is fitted but not compiled).

        Returns a new bundle (same task/metrics/known gaps, fresh circuit, new version).
        """
        stage = stage or FHECompilerStage()
        result = stage.run(
            self.pipeline, X_calibration, X_calibration, require_verification=False
        )
        if not result.compilation.is_compiled:
            raise HEBundleState(
                f"re-compilation failed: {result.compilation.error}"
            )
        return HEModelBundle(
            pipeline=self.pipeline,
            task_name=self.task_name,
            metrics=dict(self.metrics),
            stage=result,
            schema=self.schema,
            dataset_fingerprint=self.dataset_fingerprint,
            known_gaps=list(self.known_gaps),
            manifest_extra=dict(self.manifest_extra),
            federation=dict(self.federation) if self.federation is not None else None,
        )

    # -------------------------------------------------------------------- info
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary of the bundle: identity, schema, metrics and provenance."""
        return {
            "bundle_format_version": BUNDLE_FORMAT_VERSION,
            "task_name": self.task_name or self.estimator_name,
            "model_version": self.model_version,
            "created_at": self.created_at,
            "estimator": self.estimator_name,
            "schema": self.feature_schema,
            "metrics": self.metrics,
            "known_gaps": list(self.known_gaps),
            "provenance": self.provenance(),
        }


# ------------------------------------------------------------------------ module API
def _manifest_filename(directory_name: str) -> str:
    """``<name>.hebundle.manifest.json`` for a ``<name>.hebundle`` directory name."""
    stem = (
        directory_name[: -len(".hebundle")]
        if directory_name.endswith(".hebundle")
        else directory_name
    )
    return f"{stem}.hebundle.manifest.json"


def manifest_path(directory: str | Path) -> Path:
    """Locate a bundle's manifest inside its directory.

    The filename records the bundle name at save time, which survives the directory being
    copied or renamed (a copied bundle keeps its ``toy.hebundle.manifest.json`` inside
    ``restored.hebundle/``). So the lookup prefers the exact name and otherwise accepts the
    single manifest present — a directory with two manifests is ambiguous and refused.
    """
    directory = Path(directory)
    exact = directory / _manifest_filename(directory.name)
    if exact.is_file():
        return exact
    candidates = sorted(directory.glob("*.hebundle.manifest.json"))
    if not candidates:
        candidates = sorted(directory.glob("*.manifest.json"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise HEBundleIntegrityError(
            f"{directory} holds several manifests ({[item.name for item in candidates]}); "
            "a bundle directory must describe exactly one artifact set."
        )
    return exact


def save_he_bundle(
    bundle: HEModelBundle, path: str | Path, *, overwrite: bool = False, rust_export: bool = False
) -> Path:
    """Write ``bundle`` to ``path`` (see :meth:`HEModelBundle.save`)."""
    if not isinstance(bundle, HEModelBundle):
        raise TypeError("bundle must be an HEModelBundle")
    return bundle.save(path, overwrite=overwrite, rust_export=rust_export)


def verify_federation_block(block: Any) -> dict[str, Any]:
    """Validate the structure of ``configuration.federation`` (plan F2.3).

    The block is informational and immutable once sealed (the manifest digest covers it),
    so verification checks internal consistency — required fields, digest shapes, a
    non-empty party list with import hashes, and a well-formed DP marker — never that the
    referenced imports still exist on disk.

    Raises:
        HEBundleIntegrityError: When the block is malformed.
    """
    if not isinstance(block, dict):
        raise HEBundleIntegrityError("configuration.federation must be an object")
    required = (
        "schema_version",
        "aggregation_id",
        "strategy",
        "parties",
        "schema_sha256",
        "preprocessor_sha256",
        "aggregated_modelcard_sha256",
        "dp",
        "n_bits",
        "created_at",
    )
    missing = [key for key in required if key not in block]
    if missing:
        raise HEBundleIntegrityError(f"configuration.federation is missing fields {missing}")
    if block["schema_version"] != "1":
        raise HEBundleIntegrityError(
            f"configuration.federation schema_version must be '1', got "
            f"{block['schema_version']!r}"
        )
    for key in ("aggregation_id", "created_at"):
        if not isinstance(block[key], str) or not block[key]:
            raise HEBundleIntegrityError(f"configuration.federation.{key} must be a string")
    if block["strategy"] not in ("mean", "sample_weighted", "forest_union"):
        raise HEBundleIntegrityError(
            f"configuration.federation.strategy = {block['strategy']!r} is not a known strategy"
        )
    parties = block["parties"]
    if not isinstance(parties, list) or not parties:
        raise HEBundleIntegrityError("configuration.federation.parties must be a non-empty list")
    for index, party in enumerate(parties):
        if not isinstance(party, dict):
            raise HEBundleIntegrityError(
                f"configuration.federation.parties[{index}] must be an object"
            )
        for key in ("party_id", "import_id"):
            value = party.get(key)
            if not isinstance(value, str) or not value:
                raise HEBundleIntegrityError(
                    f"configuration.federation.parties[{index}].{key} must be a non-empty string"
                )
        digest = party.get("import_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise HEBundleIntegrityError(
                f"configuration.federation.parties[{index}].import_sha256 must be 64 hex chars"
            )
    for key in ("schema_sha256", "preprocessor_sha256", "aggregated_modelcard_sha256"):
        value = block[key]
        if not isinstance(value, str) or len(value) != 64:
            raise HEBundleIntegrityError(
                f"configuration.federation.{key} must be a 64-character hex digest"
            )
    n_bits = block["n_bits"]
    if isinstance(n_bits, bool) or not isinstance(n_bits, int) or n_bits < 1:
        raise HEBundleIntegrityError("configuration.federation.n_bits must be a positive integer")
    dp = block["dp"]
    if dp != "none" and not (isinstance(dp, dict) and isinstance(dp.get("mechanism"), str)):
        raise HEBundleIntegrityError(
            "configuration.federation.dp must be 'none' or an object with a mechanism"
        )
    return block


def verify_he_bundle(
    path: str | Path, *, allow_missing: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Check every artifact's SHA-256 and the manifest's own digest.

    Args:
        path: Bundle directory.
        allow_missing: Artifact names a caller legitimately does not have. The client
            SDK uses this for a ``client-specs`` extraction, which by design omits
            ``server.zip`` and ``quantized_model.joblib``; everything present is still
            checksum-verified and the manifest digest still has to match.

    Returns:
        A dict verdict, including the artifacts that were absent and — when the bundle
        carries one — the verified file list of its Rust crate.

    Raises:
        HEBundleIntegrityError: On a missing (non-allowed) artifact, a checksum
            mismatch, or a manifest-digest mismatch. A tampered or truncated artifact
            must never be loaded silently.
    """
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"HE bundle not found: {directory}")
    sidecar = manifest_path(directory)
    if not sidecar.is_file():
        raise HEBundleIntegrityError(
            f"refusing to load {directory}: no manifest at {sidecar.name}. An FHE bundle "
            "without checksums cannot be shown to be the artifact that was verified."
        )
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts") or []
    if not artifacts:
        raise HEBundleIntegrityError(f"{sidecar.name} records no artifact checksums")

    checks: list[dict[str, Any]] = []
    missing: list[str] = []
    for entry in artifacts:
        target = directory / entry["path"]
        if not target.is_file():
            if entry["path"] in allow_missing:
                missing.append(entry["path"])
                continue
            raise HEBundleIntegrityError(f"artifact missing: {entry['path']}")
        actual = sha256_file(target)
        if actual != entry["sha256"]:
            raise HEBundleIntegrityError(
                f"checksum mismatch for {entry['path']}: manifest records "
                f"{entry['sha256']}, file hashes to {actual}"
            )
        checks.append({"path": entry["path"], "sha256": actual, "bytes": target.stat().st_size})

    recorded_digest = payload.get("manifest_digest")
    if recorded_digest:
        recomputed = ExperimentManifest.from_dict(payload).digest()
        if recomputed != recorded_digest:
            raise HEBundleIntegrityError(
                f"manifest digest mismatch: recorded {recorded_digest}, recomputed {recomputed}"
            )
    federation = (payload.get("configuration") or {}).get("federation")
    if federation is not None:
        verify_federation_block(federation)
    rust_export = ((payload.get("configuration") or {}).get("fhe") or {}).get("rust_export")
    rust_checks: list[dict[str, Any]] = []
    if rust_export:
        from hesurrogate.bundle.rust_export import RustExportError, verify_rust_export

        try:
            rust_checks = verify_rust_export(directory / "rust", record=rust_export)["files"]
        except RustExportError as exc:
            raise HEBundleIntegrityError(f"rust export check failed: {exc}") from exc
    return {
        "verified": True,
        "path": str(directory),
        "artifacts": checks,
        "rust_export": rust_checks,
        "missing_allowed": missing,
        "manifest_digest": recorded_digest,
        "target": (payload.get("configuration") or {}).get("fhe", {}).get("target"),
    }


def load_he_bundle(path: str | Path, *, verify: bool = True) -> HEModelBundle:
    """Load a bundle directory, verifying checksums by default.

    The returned bundle's pipeline is **fitted but not compiled**: the circuit is
    ``server.zip``, which only the server side consumes. Call :meth:`HEModelBundle.recompile`
    on a host whose architecture matches the manifest, or ship the zips to the two sides.
    """
    directory = Path(path)
    if verify:
        verify_he_bundle(directory)
    sidecar = manifest_path(directory)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))

    preprocessor_record = joblib.load(directory / "preprocessor.joblib")
    model_record = joblib.load(directory / "quantized_model.joblib")
    estimator = _restore_estimator(model_record)

    steps = [(name, step) for name, step in preprocessor_record["preprocessor"].steps]
    steps.append((model_record["step_name"], estimator))
    pipeline = SplitFHEPipeline(steps)
    schema = dict(preprocessor_record.get("schema") or {})
    pipeline.client_feature_names_ = (
        None
        if schema.get("client_feature_names") is None
        else _as_object_array(schema["client_feature_names"])
    )
    pipeline.n_features_client_ = int(schema.get("n_features_client") or 0)
    pipeline.n_features_transformed_ = int(schema.get("n_features_transformed") or 0)
    pipeline.fhe_inputset_summary_ = None
    pipeline.fhe_circuit_ = None
    pipeline.calibration_profile_ = schema.get("calibration_profile")
    pipeline.calibration_fingerprint_ = (
        (payload.get("data") or {}).get("calibration", {}).get("fingerprint")
    )

    configuration = payload.get("configuration") or {}
    return HEModelBundle(
        pipeline=pipeline,
        task_name=payload.get("task_name"),
        metrics=dict(configuration.get("metrics") or {}),
        stage=None,
        schema=schema,
        dataset_fingerprint=(payload.get("data") or {}).get("dataset_fingerprint"),
        known_gaps=list(payload.get("known_gaps") or []),
        manifest_extra={
            key: value
            for key, value in payload.items()
            if key
            not in {
                "schema_version",
                "task_name",
                "created_at",
                "data",
                "preprocessing",
                "configuration",
                "evaluation_protocol",
                "seeds",
                "search_space",
                "evaluation_history_digest",
                "artifacts",
                "environment",
                "hardware",
                "git",
                "known_gaps",
                "leakage_warnings",
                "manifest_digest",
            }
        },
        federation=configuration.get("federation"),
        created_at=payload.get("created_at"),
    )


def _restore_estimator(record: dict[str, Any]) -> Any:
    """Rebuild the terminal estimator from its saved state."""
    import cloudpickle

    from hesurrogate.adapters.catalog import get_catalog, get_fhe_estimator

    class_path = record["class_path"]
    matches = [info for info in get_catalog().values() if info.class_path == class_path]
    if matches:
        estimator = get_fhe_estimator(matches[0].name)
    else:  # pragma: no cover - adapter-backed estimators
        module_path, _, class_name = class_path.rpartition(".")
        module = __import__(module_path, fromlist=[class_name])
        estimator = getattr(module, class_name)()
    estimator.__dict__.update(cloudpickle.loads(record["state"]))
    return estimator


def _as_object_array(values: list[Any]):
    import numpy as np

    return np.asarray(values, dtype=object)
