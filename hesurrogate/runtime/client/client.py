"""Client Cryptographic SDK for HESurrogate bundles.

Boundary: **this side holds the private key and the plaintext data.** The preprocessor
runs here, the features are quantised and encrypted here, and the decrypted result is
post-processed here. The only things that leave this object are serialized ciphertexts
and serialized evaluation keys (:mod:`hesurrogate.runtime.protocol`).

Wraps ``concrete.ml.deployment.FHEModelClient`` (imported lazily — ``import
hesurrogate`` must not pull the FHE backend). The circuit is compiled per single row:
``cpu_client.quantize_encrypt_serialize`` takes one ``(1, n_features)`` batch, so a
multi-row request is framed as one ciphertext per row. That is measured behaviour, not a
choice: a ``(3, 4)`` array is refused by the compiled circuit's own input validator.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import warnings
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.bundle.he_bundle import manifest_path, verify_he_bundle
from hesurrogate.core.split import inputset_fingerprint
from hesurrogate.runtime.client.guardrails import (
    input_range_report as build_input_range_report,
)
from hesurrogate.runtime.client.guardrails import profile_summary
from hesurrogate.runtime.client.guardrails import psi_report as build_psi_report
from hesurrogate.runtime.client.key_storage import KeyStore, resolve_keygen_seeds
from hesurrogate.runtime.protocol import (
    ProtocolError,
    RemoteResponse,
    frame_request,
    parse_response,
)

__all__ = [
    "ClientError",
    "EncryptedRequest",
    "FeatureSchemaError",
    "HEModelClient",
    "HEPayloadsError",
    "HEPAYLOADS_SCHEMA_VERSION",
    "InputRangeError",
    "KeyStorageError",
    "KeygenSeedError",
    "PreEncryptionWarning",
    "Transport",
    "read_hepayloads",
]

#: Sends an encrypted request to the server and returns the framed response.
Transport = Callable[["EncryptedRequest"], Any]

#: Schema version of the ``.hepayloads`` container (see :func:`read_hepayloads`).
HEPAYLOADS_SCHEMA_VERSION = "1"

#: Hard cap on the total uncompressed bytes a ``.hepayloads`` archive may declare.
MAX_HEPAYLOAD_BYTES = 1024 * 1024 * 1024

_PAYLOAD_ROW = re.compile(r"^row-(\d{6,})\.bin$")
_HEPAYLOAD_KEYS = {
    "schema_version",
    "schema_sha256",
    "key_set_id",
    "row_count",
    "created_at",
    "task_name",
    "model_version",
}


class ClientError(RuntimeError):
    """Base class for client-side refusals (bad bundle, bad keys, bad schema)."""


class FeatureSchemaError(ClientError, ValueError):
    """The features do not match the schema the bundle was fitted on."""


class HEPayloadsError(ClientError, ValueError):
    """A ``.hepayloads`` archive is malformed, truncated or not ciphertexts only."""


class KeyStorageError(ClientError):
    """Encrypted key storage could not be configured, written, or unlocked."""


class KeygenSeedError(ClientError, ValueError):
    """A deterministic/fixed keygen seed was requested outside a test environment."""


class PreEncryptionWarning(UserWarning):
    """Structured warning emitted before encryption (Phase G3.1).

    Attributes:
        report: JSON-safe report from
            :meth:`HEModelClient.input_range_report` describing every violation, or
            explaining why the bundle has no usable calibration profile.
    """

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        violations = report.get("violations") or []
        message = str(report.get("message") or "pre-encryption range warning")
        if violations:
            features = [
                f"{item['scope']}:{item['feature']} ({item['kind']})" for item in violations[:5]
            ]
            suffix = "" if len(violations) <= 5 else f" and {len(violations) - 5} more"
            message = f"{message}: {', '.join(features)}{suffix}"
        super().__init__(message)


class InputRangeError(FeatureSchemaError):
    """Out-of-calibration-range inputs refused before encryption (Phase G3.1).

    Attributes:
        report: JSON-safe structured report identifying the offending features, scopes
            and rows. No ciphertext has been produced when this is raised.
    """

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        violations = report.get("violations") or []
        features = [
            f"{item['scope']}:{item['feature']} ({item['kind']}, "
            f"{item['n_rows_out_of_range']} row(s))"
            for item in violations[:5]
        ]
        suffix = "" if len(violations) <= 5 else f" and {len(violations) - 5} more"
        super().__init__(
            "input_guard=reject refused "
            f"{len(violations)} out-of-range violation(s) before encryption: "
            f"{', '.join(features)}{suffix}"
        )


@dataclass(frozen=True)
class EncryptedRequest:
    """One client request: per-row ciphertexts plus the evaluation keys to run them.

    Attributes:
        payloads: Serialized ciphertexts, one per row, in row order.
        evaluation_keys: Serialized public evaluation keys.
        n_rows: Number of rows (``len(payloads)``); kept explicit so a response can be
            matched to its request without parsing the payloads.
        fingerprint: SHA-256 of the transformed (client-side) features, for audit logs.
            This never leaves the client unless the caller puts it in a log.
        task_name: Bundle task name.
        model_version: Bundle version the request is encrypted for.
    """

    payloads: tuple[bytes, ...]
    evaluation_keys: bytes
    n_rows: int
    fingerprint: str
    task_name: str
    model_version: str

    def to_bytes(self) -> bytes:
        """Frame for the wire (see :mod:`hesurrogate.runtime.protocol`)."""
        return frame_request(self.evaluation_keys, self.payloads)


class HEModelClient:
    """Encrypt, send, decrypt — with the private key never leaving this object.

    Args:
        bundle: Path to a ``.hebundle`` directory (or an object exposing one via
            ``.path``). Checksums are verified by default: a tampered ``client.zip``
            must not silently encrypt with different quantisation parameters.
        key_dir: Where the private/evaluation key set lives. Defaults to a **sibling**
            directory ``<bundle>.client-keys``; writing keys inside the bundle is
            refused because the bundle is an immutable artifact.
        max_rows: Refuse batches larger than this. Ciphertexts grow with the row count
            and a public endpoint should not accept unbounded bodies.
        on_request, on_response: Optional client-side audit hooks. They see a plaintext
            context dict (row count, feature bounds, fingerprint; and for the response,
            the decrypted output) — the server never does. A hook that raises is
            recorded in :attr:`hook_failures` and does not break inference.
        verify: Verify bundle checksums on load (default ``True``).
        task, classes: Overrides for the schema metadata, for bundles written before
            ``task``/``classes`` were recorded.
        input_guard: Opt-in pre-encryption calibration-range validation
            (``"off"``, ``"warn"``, ``"reject"``; default ``"off"``). ``"warn"`` emits a
            :class:`PreEncryptionWarning` with a structured report; ``"reject"`` raises
            :class:`InputRangeError` before any ciphertext is produced. Bounds and
            quantile sketches come from the bundle's client metadata
            (``schema["calibration_profile"]``); when absent, the guard warns once that
            validation was skipped.
        on_drift: Optional client-side drift hook. When set, every transformed batch
            computes a Population Stability Index (PSI) report against the calibration
            reference bins and calls ``on_drift(report)`` **before encryption**. A hook
            that raises is recorded in :attr:`drift_hook_failures` and never breaks
            inference. Drift stays local; the server never sees features or reports.
        drift_threshold: PSI value above which a feature is flagged in drift reports
            (default ``0.25``; the conventional "significant" band).
        key_storage: ``"encrypted"`` (default) wraps Concrete ML's plaintext
            ``key_dir`` layout in an AES-256-GCM envelope keystore; ``"plaintext"`` is
            an explicit development-only opt-out and is refused in production mode.
        kek_provider: Optional callable returning a 32-byte key-encryption key (for a
            KMS/keyring integration). Called when keys are written or unlocked.
        kek: Optional raw 32-byte KEK (bytes, base64 or 64 hex characters).
        key_passphrase: Optional passphrase; a scrypt-derived KEK wraps the per-keystore
            data-encryption key. The passphrase itself is never stored.
    """

    def __init__(
        self,
        bundle: str | Path | Any,
        *,
        key_dir: str | Path | None = None,
        max_rows: int = 512,
        on_request: Callable[[dict[str, Any]], None] | None = None,
        on_response: Callable[[dict[str, Any]], None] | None = None,
        input_guard: str = "off",
        on_drift: Callable[[dict[str, Any]], None] | None = None,
        drift_threshold: float = 0.25,
        key_storage: str = "encrypted",
        kek_provider: Callable[[], bytes] | None = None,
        kek: bytes | str | None = None,
        key_passphrase: str | None = None,
        verify: bool = True,
        task: str | None = None,
        classes: Any = None,
    ) -> None:
        directory = Path(getattr(bundle, "path", bundle))
        if not directory.is_dir():
            raise ClientError(f"{directory} is not a .hebundle directory")
        self.bundle_dir = directory
        self.verification: dict[str, Any] = {}
        if verify:
            missing = tuple(
                name
                for name in ("server.zip", "quantized_model.joblib")
                if not (directory / name).is_file()
            )
            self.verification = verify_he_bundle(directory, allow_missing=missing)

        self.manifest = json.loads(manifest_path(directory).read_text(encoding="utf-8"))
        import joblib

        record = joblib.load(directory / "preprocessor.joblib")
        self.preprocessor = record["preprocessor"]
        schema = dict(record.get("schema") or {})
        self.feature_names: list[str] | None = (
            None
            if schema.get("client_feature_names") is None
            else [str(name) for name in schema["client_feature_names"]]
        )
        self.n_features = int(schema.get("n_features_client") or 0)
        self.calibration_profile: dict[str, Any] | None = schema.get("calibration_profile")
        transformed_width = int(schema.get("n_features_transformed") or 0)
        if (
            not transformed_width
            and isinstance(self.calibration_profile, dict)
            and isinstance(self.calibration_profile.get("transformed"), dict)
        ):
            transformed_width = len(
                self.calibration_profile["transformed"].get("min") or []
            )
        self.n_features_transformed = transformed_width
        if input_guard not in ("off", "warn", "reject"):
            raise ClientError(
                f"input_guard must be 'off', 'warn' or 'reject'; got {input_guard!r}"
            )
        if on_drift is not None and not callable(on_drift):
            raise ClientError("on_drift must be callable or None")
        if isinstance(drift_threshold, bool) or not isinstance(drift_threshold, (int, float)):
            raise ClientError("drift_threshold must be a non-negative number")
        if not np.isfinite(float(drift_threshold)) or float(drift_threshold) < 0:
            raise ClientError("drift_threshold must be a finite non-negative number")
        self.input_guard = input_guard
        self.on_drift = on_drift
        self.drift_threshold = float(drift_threshold)
        self.last_input_report: dict[str, Any] | None = None
        self.last_drift_report: dict[str, Any] | None = None
        #: Failures raised by the drift hook; inference continues (client-side only).
        self.drift_hook_failures: list[dict[str, str]] = []
        self.task = task or schema.get("task") or "classifier"
        if self.task not in ("classifier", "regressor"):
            raise ClientError(f"task must be 'classifier' or 'regressor'; got {self.task!r}")
        labels = classes if classes is not None else schema.get("classes")
        self.classes: list[Any] | None = None if labels is None else list(labels)
        self.task_name = str(self.manifest.get("task_name") or "unnamed")
        self.model_version = str(
            (self.manifest.get("configuration") or {}).get("model_version")
            or (self.manifest.get("extra") or {}).get("model_version")
            or "unknown"
        )
        self.schema_sha256 = hashlib.sha256(
            json.dumps(
                {
                    "task": self.task,
                    "classes": self.classes,
                    "n_features": self.n_features,
                    "feature_names": self.feature_names,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.max_rows = int(max_rows)
        if self.max_rows < 1:
            raise ClientError("max_rows must be a positive integer")

        if key_dir is None:
            key_dir = directory.with_name(f"{directory.name}.client-keys")
        self.key_dir = Path(key_dir)
        resolved_keys = self.key_dir.resolve()
        if resolved_keys == directory.resolve() or directory in resolved_keys.parents:
            raise ClientError(
                "key_dir must live outside the bundle directory: a bundle is an immutable "
                "artifact and its checksums would stop matching once keys are written into it."
            )
        self._keystore = KeyStore(
            self.key_dir,
            task_name=self.task_name,
            model_version=self.model_version,
            key_storage=key_storage,
            kek_provider=kek_provider,
            kek=kek,
            key_passphrase=key_passphrase,
            error_cls=KeyStorageError,
            seed_error_cls=KeygenSeedError,
        )
        self.key_storage = self._keystore.key_storage
        self.on_request = on_request
        self.on_response = on_response
        #: Failures raised by audit hooks. Inference continues; the audit is best-effort.
        self.hook_failures: list[dict[str, str]] = []
        self._client: Any = None

    # ------------------------------------------------------------------- metadata
    @property
    def client_specs_sha256(self) -> str | None:
        """SHA-256 of ``client.zip`` as recorded in the manifest (``None`` if absent)."""
        for artifact in self.manifest.get("artifacts") or []:
            if artifact.get("path") == "client.zip":
                return artifact.get("sha256")
        return None

    @property
    def key_set_id(self) -> str | None:
        """Keyset id from the encrypted envelope, plaintext meta, or legacy dirs."""
        return self._keystore.key_set_id

    def health(self) -> dict[str, Any]:
        """What this client knows, without touching key material."""
        return {
            "task_name": self.task_name,
            "model_version": self.model_version,
            "task": self.task,
            "classes": self.classes,
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "client_specs_sha256": self.client_specs_sha256,
            "has_keys": self.key_set_id is not None,
            "mode": "client",
            "input_guard": self.input_guard,
            "drift_hook": self.on_drift is not None,
            "calibration_profile": profile_summary(
                self.calibration_profile, self.n_features, self.n_features_transformed
            ),
            "key_storage": self._keystore.health(),
        }

    # ----------------------------------------------------------------------- keys
    def _new_cpu_client(self, key_dir: Path) -> Any:
        """Construct a fresh Concrete FHEModelClient pointed at ``key_dir``."""
        from concrete.ml.deployment import FHEModelClient

        client = FHEModelClient(str(self.bundle_dir), key_dir=str(key_dir))
        client.load()
        return client

    @staticmethod
    def _load_keyset_into_memory(cpu: Any, keygen: dict[str, Any]) -> None:
        """Load an existing concrete keyset from cache into memory.

        Concrete derives its cache-directory name from the keygen seeds, so passing
        the persisted seeds is what makes the decrypted files a cache hit. Falls back
        to ``generate_private_and_evaluation_keys`` for minimal test doubles.
        """
        inner = getattr(cpu, "client", None)
        if inner is not None and hasattr(inner, "keygen"):
            inner.keygen(
                force=False,
                secret_seed=keygen["secret_seed"],
                encryption_seed=keygen["encryption_seed"],
            )
        else:  # pragma: no cover - minimal stubs
            cpu.generate_private_and_evaluation_keys(force=False)

    def _cpu_client(self):
        if self._client is not None:
            return self._client
        if self._keystore.key_storage == "plaintext":
            if self._keystore.is_production:
                raise KeyStorageError(
                    "unencrypted private key storage is refused in production mode"
                )
            if self.key_set_id is None:
                raise ClientError(
                    "no key set for this bundle: call generate_keys() before preparing "
                    "an encrypted request"
                )
            cpu = self._new_cpu_client(self.key_dir)
            if self._keystore.read_plaintext_meta() is not None:
                self._load_keyset_into_memory(cpu, self._keystore.plaintext_keygen_info())
            else:  # legacy plaintext keys from concrete's default keygen path
                cpu.generate_private_and_evaluation_keys(force=False)
            self._client = cpu
            return cpu
        # Encrypted keystore: decrypt into an ephemeral 0700 directory, load into
        # Concrete's memory, verify the public evaluation-key digest, then delete the
        # plaintext files immediately.
        self._keystore.migrate_legacy_to_encrypted()
        if not self._keystore.exists():
            raise ClientError(
                "no key set for this bundle: call generate_keys() before preparing "
                "an encrypted request"
            )
        work, meta, expected_eval_sha = self._keystore.load_encrypted()
        try:
            keygen = meta["keygen"]
            if self._keystore.is_production and str(keygen.get("seed_source")).startswith(
                "test"
            ):
                raise KeygenSeedError(
                    "refusing to load a keystore generated with fixed test keygen seeds "
                    "in production mode; regenerate keys with OS entropy"
                )
            cpu = self._new_cpu_client(work)
            self._load_keyset_into_memory(cpu, keygen)
            if expected_eval_sha:
                actual = hashlib.sha256(cpu.get_serialized_evaluation_keys()).hexdigest()
                if actual != expected_eval_sha:
                    raise KeyStorageError(
                        "the unlocked keyset does not match the stored evaluation-key "
                        "digest; refusing to continue"
                    )
        finally:
            self._keystore.cleanup_work_dir(work)
        self._client = cpu
        return cpu

    def generate_keys(
        self,
        *,
        force: bool = False,
        secret_seed: int | None = None,
        encryption_seed: int | None = None,
    ) -> Path:
        """Generate (or reuse) the private + evaluation key set on this machine.

        Args:
            force: Regenerate even when a key set exists. Every ciphertext encrypted
                with the previous private key becomes undecryptable, so this is opt-in.
            secret_seed: Fixed private-key seed — **test environments only**. Refused
                outside a test environment; omit it to use 128-bit OS entropy.
            encryption_seed: Fixed encryption seed — **test environments only**.

        Returns:
            The key directory.

        Raises:
            KeygenSeedError: When fixed seeds are requested outside a test environment
                or are not 128-bit integers.
            KeyStorageError: When encrypted storage is unavailable/refused (production
                mode requires a KEK and refuses plaintext persistence).
        """
        secret, encryption, seed_source = resolve_keygen_seeds(
            secret_seed, encryption_seed, error_cls=KeygenSeedError
        )
        keygen = {
            "secret_seed": secret,
            "encryption_seed": encryption,
            "seed_source": seed_source,
        }
        if self._keystore.key_storage == "plaintext":
            return self._generate_plaintext(force=force, keygen=keygen)
        return self._generate_encrypted(force=force, keygen=keygen)

    def _generate_encrypted(self, *, force: bool, keygen: dict[str, Any]) -> Path:
        if not force and self.key_set_id is not None:
            self._cpu_client()
            return self.key_dir
        self._keystore.assert_can_write_encrypted()
        self._client = None
        work = self._keystore.new_work_dir()
        cpu = None
        try:
            cpu = self._new_cpu_client(work)
            inner = getattr(cpu, "client", None)
            if inner is not None and hasattr(inner, "keygen"):
                inner.keygen(
                    force=True,
                    secret_seed=keygen["secret_seed"],
                    encryption_seed=keygen["encryption_seed"],
                )
            else:  # pragma: no cover - minimal stubs
                cpu.generate_private_and_evaluation_keys(force=True)
            eval_sha = hashlib.sha256(cpu.get_serialized_evaluation_keys()).hexdigest()
            self._keystore.save_encrypted_from_work(
                work, keygen=keygen, evaluation_key_sha256=eval_sha
            )
        finally:
            self._keystore.cleanup_work_dir(work)
        # A fresh encrypted key set replaces any legacy plaintext material (dev only;
        # production refuses legacy plaintext keys at construction).
        for legacy_id in self._keystore.legacy_key_set_ids():
            shutil.rmtree(self.key_dir / legacy_id, ignore_errors=True)
        try:
            self._keystore.plaintext_meta_path().unlink()
        except OSError:
            pass
        self._client = cpu
        return self.key_dir

    def _generate_plaintext(self, *, force: bool, keygen: dict[str, Any]) -> Path:
        if self._keystore.is_production:
            raise KeyStorageError(
                "unencrypted private key persistence is refused in production mode"
            )
        if not force and self.key_set_id is not None:
            self._cpu_client()
            return self.key_dir
        self._client = None
        self.key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.key_dir, 0o700)
        for legacy_id in self._keystore.legacy_key_set_ids():
            shutil.rmtree(self.key_dir / legacy_id, ignore_errors=True)
        try:
            self._keystore.plaintext_meta_path().unlink()
        except OSError:
            pass
        cpu = self._new_cpu_client(self.key_dir)
        inner = getattr(cpu, "client", None)
        if inner is not None and hasattr(inner, "keygen"):
            inner.keygen(
                force=True,
                secret_seed=keygen["secret_seed"],
                encryption_seed=keygen["encryption_seed"],
            )
        else:  # pragma: no cover - minimal stubs
            cpu.generate_private_and_evaluation_keys(force=True)
        key_set_id = self._keystore.legacy_key_set_ids()
        if not key_set_id:
            raise KeyStorageError("concrete generated no plaintext keyset directory")
        self._keystore.save_plaintext_meta(key_set_id[0], keygen)
        self._client = cpu
        return self.key_dir

    def evaluation_keys(self) -> bytes:
        """Serialized public evaluation keys for the current key set."""
        return self._cpu_client().get_serialized_evaluation_keys()

    def close(self) -> None:
        """Drop cached client state and remove any ephemeral key directories."""
        self._client = None
        self._keystore.cleanup_all()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self._keystore.cleanup_all()
        except Exception:
            pass

    # ----------------------------------------------------------------- features
    def _validate(self, X: Any) -> None:
        if hasattr(X, "columns"):
            columns = [str(column) for column in X.columns]
            if self.feature_names is not None and columns != self.feature_names:
                raise FeatureSchemaError(
                    "Column mismatch on the client side of the FHE boundary. Expected "
                    f"(in order) {self.feature_names}, got {columns}. Reordering features "
                    "changes what the circuit computes."
                )
            width = len(columns)
        else:
            array = np.asarray(X)
            if array.ndim != 2:
                raise FeatureSchemaError(f"features must be 2-D, got shape {array.shape}")
            width = array.shape[1]
        if self.n_features and width != self.n_features:
            raise FeatureSchemaError(
                f"bundle expects {self.n_features} client features, got {width}"
            )
        n_rows = len(X)
        if n_rows < 1:
            raise FeatureSchemaError("a request must carry at least one row")
        if n_rows > self.max_rows:
            raise FeatureSchemaError(
                f"{n_rows} rows exceed the client's max_rows={self.max_rows}; split the batch"
            )
        try:
            values = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as error:
            raise FeatureSchemaError(
                f"features must be numeric; converting them failed with {error}"
            ) from error
        if not np.all(np.isfinite(values)):
            raise FeatureSchemaError(
                "features contain NaN/inf; impute on the client before encrypting"
            )

    def _prepare_arrays(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Validate the schema and return raw + preprocessed client arrays."""
        self._validate(X)
        raw = np.asarray(X, dtype=np.float64)
        transformed = np.asarray(self.preprocessor.transform(X), dtype=np.float64)
        return raw, transformed

    def input_range_report(self, X: Any) -> dict[str, Any]:
        """Pure-diagnostic pre-encryption range report for ``X`` (no warning/raise).

        Side of the FHE boundary: **client** (plaintext); nothing leaves the client.
        The report has the same structure carried by
        :class:`PreEncryptionWarning` / :class:`InputRangeError`, and is stored in
        :attr:`last_input_report`.
        """
        raw, transformed = self._prepare_arrays(X)
        report = build_input_range_report(
            raw,
            transformed,
            self.calibration_profile,
            feature_names=self.feature_names,
            policy=self.input_guard,
        )
        self.last_input_report = report
        return report

    def drift_report(self, X: Any) -> dict[str, Any]:
        """Compute the client-side PSI drift report for ``X`` (plaintext, local).

        Side of the FHE boundary: **client**; the report never leaves the client unless
        the caller logs it. Uses the bundle's calibration decile bins and reference
        proportions. The same report is delivered to ``on_drift`` during encryption.
        """
        raw, transformed = self._prepare_arrays(X)
        report = build_psi_report(
            raw,
            transformed,
            self.calibration_profile,
            feature_names=self.feature_names,
            threshold=self.drift_threshold,
        )
        self.last_drift_report = report
        return report

    def _guard_and_drift(self, raw: np.ndarray, transformed: np.ndarray) -> None:
        if self.input_guard != "off":
            report = build_input_range_report(
                raw,
                transformed,
                self.calibration_profile,
                feature_names=self.feature_names,
                policy=self.input_guard,
            )
            self.last_input_report = report
            if not report["profile_available"]:
                warnings.warn(PreEncryptionWarning(report), stacklevel=3)
            elif not report["ok"]:
                if self.input_guard == "reject":
                    raise InputRangeError(report)
                warnings.warn(PreEncryptionWarning(report), stacklevel=3)
        if self.on_drift is not None:
            report = build_psi_report(
                raw,
                transformed,
                self.calibration_profile,
                feature_names=self.feature_names,
                threshold=self.drift_threshold,
            )
            self.last_drift_report = report
            self._hook_drift(report)

    def transform(self, X: Any) -> np.ndarray:
        """Validate the schema, run the client preprocessor, and apply guardrails.

        Side of the FHE boundary: **client** (plaintext, pre-encryption). When
        ``input_guard`` is ``"warn"``/``"reject"``, out-of-calibration-range raw or
        transformed features emit a structured :class:`PreEncryptionWarning` or raise
        :class:`InputRangeError` before any ciphertext is created. When ``on_drift`` is
        set, a structured PSI drift report is delivered to the hook before encryption.
        """
        raw, transformed = self._prepare_arrays(X)
        self._guard_and_drift(raw, transformed)
        return transformed

    # ------------------------------------------------------------------ encrypt
    def prepare_request(self, X: Any) -> EncryptedRequest:
        """Transform, quantise and encrypt one batch.

        Args:
            X: Raw client-side features (array or frame), already in the schema the
                bundle was fitted on.

        Returns:
            An :class:`EncryptedRequest`; its ``to_bytes()`` is the HTTP body.

        Raises:
            FeatureSchemaError: On a schema/width/NaN/batch-size violation.
            ClientError: If no key set exists yet.
        """
        transformed = self.transform(X)
        if self.key_set_id is None:
            raise ClientError(
                "no key set for this bundle: call generate_keys() before preparing a request"
            )
        client = self._cpu_client()
        payloads: list[bytes] = []
        for index in range(transformed.shape[0]):
            serialized = client.quantize_encrypt_serialize(transformed[index : index + 1])
            if isinstance(serialized, tuple):  # pragma: no cover - multi-output circuit
                if len(serialized) != 1:
                    raise ClientError(
                        "this circuit returns several outputs; the HESurrogate wire format "
                        "carries one ciphertext per row"
                    )
                serialized = serialized[0]
            payloads.append(bytes(serialized))
        request = EncryptedRequest(
            payloads=tuple(payloads),
            evaluation_keys=self.evaluation_keys(),
            n_rows=int(transformed.shape[0]),
            fingerprint=inputset_fingerprint(transformed),
            task_name=self.task_name,
            model_version=self.model_version,
        )
        self._hook(
            self.on_request,
            {
                "event": "request",
                "row_index": list(range(request.n_rows)),
                "n_rows": request.n_rows,
                "feature_names": self.feature_names,
                "fingerprint": request.fingerprint,
                "feature_bounds": {
                    "min": np.asarray(transformed, dtype=float).min(axis=0).tolist(),
                    "max": np.asarray(transformed, dtype=float).max(axis=0).tolist(),
                },
                "input_guard": self.last_input_report,
                "drift": self.last_drift_report,
                "task": self.task,
                "task_name": self.task_name,
                "model_version": self.model_version,
            },
        )
        return request

    @staticmethod
    def _chunk(X: Any, start: int, stop: int) -> Any:
        if hasattr(X, "iloc"):
            return X.iloc[start:stop]
        return np.asarray(X)[start:stop]

    def encrypt_rows(self, X: Any) -> list[bytes]:
        """Encrypt every row to one serialized ciphertext (supports large datasets).

        Side of the FHE boundary: **client** (plaintext in, ciphertexts out). ``X`` may be
        larger than ``max_rows``: it is split into chunks of at most ``max_rows`` rows,
        each chunk is transformed and encrypted row by row, and the payloads are returned
        in input order. This returns raw ciphertext bytes only — no evaluation keys and
        no request frame (use :meth:`prepare_request` for one wire request, or
        :meth:`write_hepayloads` for a ``.hepayloads`` archive).

        Raises:
            ClientError: If no key set exists yet.
            FeatureSchemaError: On empty input or a schema violation in any chunk.
        """
        if self.key_set_id is None:
            raise ClientError(
                "no key set for this bundle: call generate_keys() before encrypting"
            )
        n_rows = len(X)
        if n_rows < 1:
            raise FeatureSchemaError("a request must carry at least one row")
        cpu_client = self._cpu_client()
        payloads: list[bytes] = []
        for start in range(0, n_rows, self.max_rows):
            stop = min(start + self.max_rows, n_rows)
            transformed = self.transform(self._chunk(X, start, stop))
            for index in range(transformed.shape[0]):
                serialized = cpu_client.quantize_encrypt_serialize(
                    transformed[index : index + 1]
                )
                if isinstance(serialized, tuple):  # pragma: no cover - multi-output circuit
                    if len(serialized) != 1:
                        raise ClientError(
                            "this circuit returns several outputs; the HESurrogate wire "
                            "format carries one ciphertext per row"
                        )
                    serialized = serialized[0]
                payloads.append(bytes(serialized))
            self._hook(
                self.on_request,
                {
                    "event": "request",
                    "row_index": list(range(start, stop)),
                    "n_rows": int(transformed.shape[0]),
                    "feature_names": self.feature_names,
                    "fingerprint": inputset_fingerprint(transformed),
                    "feature_bounds": {
                        "min": np.asarray(transformed, dtype=float).min(axis=0).tolist(),
                        "max": np.asarray(transformed, dtype=float).max(axis=0).tolist(),
                    },
                    "input_guard": self.last_input_report,
                    "drift": self.last_drift_report,
                    "task": self.task,
                    "task_name": self.task_name,
                    "model_version": self.model_version,
                },
            )
        return payloads

    def write_hepayloads(
        self, X: Any, path: str | Path, *, created_at: str | None = None
    ) -> dict[str, Any]:
        """Encrypt every row and write a ciphertext-only ``.hepayloads`` archive.

        Side of the FHE boundary: **client**. The archive is a ZIP containing
        ``request.json`` (schema version, schema hash, key-set id, row count, created-at,
        task name, model version — never feature names/values) and ``row-NNNNNN.bin``
        ciphertexts. Written atomically next to the target path. Returns the recorded
        metadata plus ``path``.
        """
        if self.key_set_id is None:
            raise ClientError(
                "no key set for this bundle: call generate_keys() before encrypting"
            )
        payloads = self.encrypt_rows(X)
        meta = {
            "schema_version": HEPAYLOADS_SCHEMA_VERSION,
            "schema_sha256": self.schema_sha256,
            "key_set_id": str(self.key_set_id),
            "row_count": len(payloads),
            "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            "task_name": self.task_name,
            "model_version": self.model_version,
        }
        _validate_request_meta(meta)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(
            prefix=f"{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(handle)
        try:
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr(
                    "request.json", json.dumps(meta, sort_keys=True, indent=2) + "\n"
                )
                for index, payload in enumerate(payloads):
                    archive.writestr(f"row-{index:06d}.bin", payload)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return {"path": str(target), **meta}

    def load_hepayloads(self, path: str | Path) -> list[bytes]:
        """Read a ``.hepayloads`` archive and verify it belongs to this client.

        Side of the FHE boundary: **client**. The archive is validated structurally by
        :func:`read_hepayloads`; then its schema hash, key-set id (when keys exist) and
        model version must match this client, so payloads cannot be silently decrypted
        under another circuit or private key.
        """
        meta, payloads = read_hepayloads(path)
        if meta["schema_sha256"] != self.schema_sha256:
            raise HEPayloadsError(
                "payloads schema hash does not match this client's feature schema; the "
                "archive was encrypted for a different preprocessor/feature order"
            )
        if meta["model_version"] != self.model_version:
            raise HEPayloadsError(
                f"payloads were encrypted for model version {meta['model_version']!r}, "
                f"but this client holds {self.model_version!r}"
            )
        if meta["task_name"] != self.task_name:
            raise HEPayloadsError(
                f"payloads were encrypted for task {meta['task_name']!r}, "
                f"but this client holds {self.task_name!r}"
            )
        current = self.key_set_id
        if current is not None and meta["key_set_id"] != current:
            raise HEPayloadsError(
                f"payloads were encrypted with key set {meta['key_set_id']!r}, but this "
                f"client holds key set {current!r}; the private key cannot decrypt them"
            )
        return payloads

    # ------------------------------------------------------------------ decrypt
    def decrypt(self, response: bytes | RemoteResponse, *, n_rows: int | None = None) -> np.ndarray:
        """Decrypt and dequantise a framed response into raw circuit outputs.

        Args:
            response: Bytes from the server, or its :class:`RemoteResponse`.
            n_rows: Expected row count; a mismatch is a protocol error rather than a
                silently misaligned batch.

        Returns:
            ``(n_rows, n_outputs)`` float array (classifier logits/probabilities, or the
            regressor's single column).
        """
        data = response.to_bytes() if isinstance(response, RemoteResponse) else bytes(response)
        payloads = parse_response(data)
        if n_rows is not None and len(payloads) != n_rows:
            raise ProtocolError(
                f"response carries {len(payloads)} rows but the request had {n_rows}"
            )
        client = self._cpu_client()
        rows = [
            np.asarray(
                client.deserialize_decrypt_dequantize(payload), dtype=np.float64
            ).reshape(1, -1)
            for payload in payloads
        ]
        stacked = np.vstack(rows)
        self._hook(
            self.on_response,
            {
                "event": "response",
                "n_rows": int(stacked.shape[0]),
                "n_outputs": int(stacked.shape[1]),
                "task": self.task,
                "task_name": self.task_name,
                "model_version": self.model_version,
            },
        )
        return stacked

    def _labels(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 2 or values.shape[1] < 1:
            raise ClientError(f"classifier output has shape {values.shape}")
        classes = self.classes if self.classes is not None else list(range(values.shape[1]))
        if len(classes) != values.shape[1]:
            raise ClientError(
                f"{len(classes)} class labels but the circuit returned {values.shape[1]} outputs"
            )
        return np.asarray(classes)[np.argmax(values, axis=1)]

    # ------------------------------------------------------------------ predict
    def predict(self, X: Any, send: Transport) -> np.ndarray:
        """End-to-end: labels for a classifier, values for a regressor.

        Args:
            X: Raw client-side features.
            send: Callable taking the :class:`EncryptedRequest` and returning the framed
                response (an HTTP client, or the in-process runtime server).

        Returns:
            ``(n_rows,)`` array of labels or regression values.
        """
        request = self.prepare_request(X)
        values = self.decrypt(send(request), n_rows=request.n_rows)
        if self.task == "classifier":
            return self._labels(values)
        return values[:, 0]

    def predict_proba(self, X: Any, send: Transport) -> np.ndarray:
        """Class probabilities from the encrypted circuit (classifiers only)."""
        if self.task != "classifier":
            raise ClientError("predict_proba needs a classifier bundle")
        request = self.prepare_request(X)
        return self.decrypt(send(request), n_rows=request.n_rows)

    def predict_batch(
        self,
        X: Any,
        send: Transport,
        *,
        chunk_size: int | None = None,
        proba: bool = False,
    ) -> np.ndarray:
        """Encrypt, send and decrypt an arbitrary batch in streamed chunks.

        Side of the FHE boundary: **client** transformation/encryption/decryption around a
        server transport call. ``chunk_size`` defaults to ``max_rows`` and may not exceed
        it; each chunk becomes one :class:`EncryptedRequest`, ``send`` is called once per
        chunk and its response is decrypted immediately, so only one chunk of ciphertexts
        is decrypted in memory at a time. Returns labels for a classifier
        (``proba=False``), class probabilities (``proba=True``) or regression values.

        Raises:
            ClientError: ``proba=True`` on a regressor, or an invalid ``chunk_size``.
            FeatureSchemaError: On empty input or any chunk's schema violation.
        """
        if proba and self.task != "classifier":
            raise ClientError("proba=True needs a classifier bundle")
        n_rows = len(X)
        if n_rows < 1:
            raise FeatureSchemaError("a request must carry at least one row")
        if chunk_size is None:
            stride = min(n_rows, self.max_rows)
        else:
            if (
                isinstance(chunk_size, bool)
                or not isinstance(chunk_size, int)
                or chunk_size < 1
            ):
                raise ClientError("chunk_size must be a positive integer")
            if chunk_size > self.max_rows:
                raise ClientError(
                    f"chunk_size={chunk_size} exceeds max_rows={self.max_rows}; lower "
                    "chunk_size or raise max_rows deliberately"
                )
            stride = chunk_size
        outputs: list[np.ndarray] = []
        for start in range(0, n_rows, stride):
            chunk = self._chunk(X, start, min(start + stride, n_rows))
            request = self.prepare_request(chunk)
            values = self.decrypt(send(request), n_rows=request.n_rows)
            if self.task == "classifier" and not proba:
                outputs.append(self._labels(values))
            elif self.task == "classifier":
                outputs.append(values)
            else:
                outputs.append(values[:, 0])
        return np.concatenate(outputs, axis=0)

    # -------------------------------------------------------------------- hooks
    def _hook_drift(self, report: dict[str, Any]) -> None:
        if self.on_drift is None:
            return
        try:
            self.on_drift(report)
        except Exception as error:  # drift logging must not break inference
            self.drift_hook_failures.append(
                {"event": "drift", "error": f"{type(error).__name__}: {error}"}
            )

    def _hook(self, hook: Callable[[dict[str, Any]], None] | None, context: dict[str, Any]) -> None:
        if hook is None:
            return
        try:
            hook(context)
        except Exception as error:  # audit must not break inference
            self.hook_failures.append(
                {"event": context.get("event", "?"), "error": f"{type(error).__name__}: {error}"}
            )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"HEModelClient({self.task_name}@{self.model_version}, task={self.task}, "
            f"features={self.n_features}, keys={'yes' if self.key_set_id else 'no'})"
        )

    # ------------------------------------------------------------------ payloads


def _validate_request_meta(meta: Any) -> dict[str, Any]:
    """Validate the ``request.json`` metadata of a ``.hepayloads`` container."""
    if not isinstance(meta, dict):
        raise HEPayloadsError("request.json must be a JSON object")
    names = set(meta)
    missing = sorted(_HEPAYLOAD_KEYS - names)
    extra = sorted(names - _HEPAYLOAD_KEYS)
    if missing:
        raise HEPayloadsError(
            f"request.json is missing fields: {', '.join(missing)}"
        )
    if extra:
        raise HEPayloadsError(
            f"request.json has unexpected fields: {', '.join(extra)}"
        )
    if meta["schema_version"] != HEPAYLOADS_SCHEMA_VERSION:
        raise HEPayloadsError(
            f"unsupported .hepayloads schema_version {meta['schema_version']!r}; "
            f"expected {HEPAYLOADS_SCHEMA_VERSION!r}"
        )
    schema_sha = meta["schema_sha256"]
    if not isinstance(schema_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", schema_sha):
        raise HEPayloadsError(
            "request.json schema_sha256 must be a 64-character lowercase hex digest"
        )
    key_set = meta["key_set_id"]
    if not isinstance(key_set, str) or not key_set.strip():
        raise HEPayloadsError("request.json key_set_id must be a non-empty string")
    row_count = meta["row_count"]
    if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 1:
        raise HEPayloadsError("request.json row_count must be a positive integer")
    if row_count > 1_000_000:
        raise HEPayloadsError(
            f"request.json row_count={row_count} exceeds the .hepayloads row cap"
        )
    if not isinstance(meta["created_at"], str) or not meta["created_at"].strip():
        raise HEPayloadsError("request.json created_at must be a non-empty string")
    for field in ("task_name", "model_version"):
        if not isinstance(meta[field], str) or not meta[field].strip():
            raise HEPayloadsError(f"request.json {field} must be a non-empty string")
    return meta


def read_hepayloads(path: str | Path) -> tuple[dict[str, Any], list[bytes]]:
    """Read and validate a ``.hepayloads`` archive (client-side, ciphertext-only).

    The archive must contain exactly ``request.json`` and ``row-NNNNNN.bin`` members in
    row order. Membership is an allow-list: any extra member (a plaintext CSV, a pickled
    object, a directory entry) is refused by name, as are duplicate names, encrypted zip
    members, declared sizes above the byte cap, malformed metadata, a missing/extra row,
    empty payloads and a corrupt or truncated archive (ZIP CRC / central-directory check).

    Returns:
        ``(request_metadata, payloads)`` with payloads in row order.

    Raises:
        HEPayloadsError: On any structural or integrity failure.
    """
    source = Path(path)
    if not source.is_file():
        raise HEPayloadsError(f"{source} is not a file")
    try:
        with zipfile.ZipFile(source) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise HEPayloadsError("archive contains duplicate member names")
            for info in infos:
                if info.is_dir():
                    raise HEPayloadsError(
                        f"directories are not allowed in .hepayloads: {info.filename!r}"
                    )
                if info.flag_bits & 0x1:
                    raise HEPayloadsError(
                        f"encrypted zip member {info.filename!r} is not supported"
                    )
            if "request.json" not in names:
                raise HEPayloadsError("archive is missing request.json")
            declared = sum(info.file_size for info in infos)
            if declared > MAX_HEPAYLOAD_BYTES:
                raise HEPayloadsError(
                    f"archive declares {declared} uncompressed bytes; "
                    f"the limit is {MAX_HEPAYLOAD_BYTES}"
                )
            try:
                raw_meta = archive.read("request.json")
            except (zipfile.BadZipFile, OSError, RuntimeError, zlib.error) as error:
                raise HEPayloadsError(f"corrupt request.json: {error}") from error
            try:
                meta = _validate_request_meta(json.loads(raw_meta.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise HEPayloadsError(f"request.json is not valid JSON: {error}") from error
            row_count = meta["row_count"]
            expected = {f"row-{index:06d}.bin" for index in range(row_count)}
            allowed = expected | {"request.json"}
            unexpected = sorted(set(names) - allowed)
            if unexpected:
                raise HEPayloadsError(
                    "archive contains members other than request.json and row-*.bin: "
                    + ", ".join(repr(name) for name in unexpected)
                )
            missing = sorted(expected - set(names))
            if missing:
                raise HEPayloadsError(
                    "archive is missing row payloads: " + ", ".join(missing)
                )
            payloads: list[bytes] = []
            for index in range(row_count):
                member = f"row-{index:06d}.bin"
                try:
                    data = archive.read(member)
                except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, RuntimeError,
                        zlib.error) as error:
                    raise HEPayloadsError(
                        f"corrupt or truncated payload {member}: {error}"
                    ) from error
                if not data:
                    raise HEPayloadsError(f"payload {member} is empty")
                payloads.append(data)
            return meta, payloads
    except zipfile.BadZipFile as error:
        raise HEPayloadsError(
            f"{source} is not a readable .hepayloads archive: {error}"
        ) from error
    except OSError as error:
        raise HEPayloadsError(f"could not read {source}: {error}") from error
