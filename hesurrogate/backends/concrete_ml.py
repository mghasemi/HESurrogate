"""Concrete ML single-key TFHE implementation of :class:`CryptoBackend`.

This module is the single adapter for the Concrete ML deployment/runtime primitives:
client/server construction, keygen/loading, quantised encryption/decryption, circuit
export and serialized evaluation-key handling. ``import hesurrogate`` and
``import hesurrogate.backends`` do **not** import ``concrete`` or ``torch`` — every
Concrete import happens inside a method.

Concrete ML is a single-key TFHE backend: threshold keys, DKG, homomorphic
addition/scaling, re-encryption and threshold decryption are advertised as
unsupported in :meth:`capabilities` and raise :class:`BackendNotSupportedError`.
"""

from __future__ import annotations

import base64
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from hesurrogate.backends.base import (
    BackendCapabilities,
    BackendError,
    BackendNotSupportedError,
    CiphertextBatch,
    CompiledCircuit,
    CompileRequest,
    CryptoBackend,
    KeyMaterial,
    KeyMaterialError,
    KeyRequest,
)
from hesurrogate.backends.policy import KeyPolicy

__all__ = [
    "KEY_MATERIAL_SCHEMA",
    "CompileError",
    "ConcreteMLBackend",
    "KeyRequestError",
]

KEY_MATERIAL_SCHEMA = "hesurrogate-crypto-key-material/1"
_MATERIAL_KEYS = {"schema", "backend", "key_id", "public_key", "metadata"}


class ConcreteMLBackend(CryptoBackend):
    """Single-key TFHE backend backed by Concrete ML ``FHEModelClient``/``Server``.

    Args:
        policy: Key policy validated against this backend at construction.
        key_storage: Default client key persistence for high-level key generation
            (``"encrypted"`` default; ``"plaintext"`` only with a policy allowing it).
        kek_provider, kek, key_passphrase: Client keystore KEK configuration used when
            ``generate_key_material`` builds or reloads a client from public metadata.
        max_rows: Default client batch-size cap.
    """

    name: ClassVar[str] = "concrete-ml"
    ciphertext_format: ClassVar[str] = "concrete"

    def __init__(
        self,
        *,
        policy: KeyPolicy | None = None,
        key_storage: str = "encrypted",
        kek_provider: Any = None,
        kek: Any = None,
        key_passphrase: str | None = None,
        max_rows: int = 512,
    ) -> None:
        self.policy = policy or KeyPolicy(backend=self.name)
        self.key_storage = key_storage
        self.kek_provider = kek_provider
        self.kek = kek
        self.key_passphrase = key_passphrase
        self.max_rows = int(max_rows)
        self.validate_policy(self.policy)

    # ---------------------------------------------------------------- metadata
    @classmethod
    def is_available(cls) -> bool:
        """Whether the Concrete ML/FHE packages are importable (without importing them)."""
        import importlib.util

        try:
            return (
                importlib.util.find_spec("concrete.ml") is not None
                and importlib.util.find_spec("concrete.fhe") is not None
            )
        except (ImportError, ValueError):
            return False

    def capabilities(self) -> BackendCapabilities:
        """Single-key TFHE capabilities: serving only, no threshold/homomorphic ops."""
        return BackendCapabilities(
            name=self.name,
            ciphertext_formats=("concrete",),
            supports_simulation=True,
            supports_threshold=False,
            supports_dkg=False,
            supports_homomorphic_add=False,
            supports_homomorphic_scale=False,
            supports_reencryption=False,
            supports_encrypted_aggregation=False,
        )

    def validate_policy(self, policy: KeyPolicy) -> None:
        """Validate ``policy`` against this backend's id, formats and capabilities."""
        policy.validate_backend(self)

    # ---------------------------------------------------- low-level primitives
    # These wrap the exact Concrete calls used by the serving runtime and bundle
    # writer; the client/server modules call them instead of importing concrete.
    def create_client(self, bundle_dir: str | Path, key_dir: str | Path) -> Any:
        """Construct and load Concrete's ``FHEModelClient`` for a bundle."""
        from concrete.ml.deployment import FHEModelClient

        client = FHEModelClient(str(bundle_dir), key_dir=str(key_dir))
        client.load()
        return client

    def generate_client_keyset(
        self,
        cpu_client: Any,
        *,
        force: bool = False,
        secret_seed: int | None = None,
        encryption_seed: int | None = None,
    ) -> None:
        """Generate a Concrete keyset with explicit seeds (or its legacy default)."""
        inner = getattr(cpu_client, "client", None)
        if inner is not None and hasattr(inner, "keygen"):
            inner.keygen(
                force=force,
                secret_seed=secret_seed,
                encryption_seed=encryption_seed,
            )
        else:  # minimal test doubles
            cpu_client.generate_private_and_evaluation_keys(force=force)

    def load_client_keyset(self, cpu_client: Any, keygen: dict[str, Any]) -> None:
        """Load an existing Concrete keyset from cache into memory using its seeds."""
        inner = getattr(cpu_client, "client", None)
        if inner is not None and hasattr(inner, "keygen"):
            inner.keygen(
                force=False,
                secret_seed=keygen["secret_seed"],
                encryption_seed=keygen["encryption_seed"],
            )
        else:  # minimal test doubles
            cpu_client.generate_private_and_evaluation_keys(force=False)

    def serialized_evaluation_keys(self, cpu_client: Any) -> bytes:
        """Serialize the client's public evaluation keys."""
        return bytes(cpu_client.get_serialized_evaluation_keys())

    def quantize_encrypt(self, cpu_client: Any, batch: Any) -> bytes:
        """Quantise/encrypt one row-batch and return one serialized ciphertext."""
        serialized = cpu_client.quantize_encrypt_serialize(batch)
        if isinstance(serialized, tuple):
            if len(serialized) != 1:
                raise BackendError(
                    "this concrete circuit returns several outputs; the HESurrogate wire "
                    "format carries one ciphertext per row"
                )
            serialized = serialized[0]
        return bytes(serialized)

    def decrypt_payload(self, cpu_client: Any, payload: bytes) -> Any:
        """Decrypt and dequantise one serialized response ciphertext."""
        import numpy as np

        return np.asarray(
            cpu_client.deserialize_decrypt_dequantize(payload), dtype=np.float64
        )

    def create_server(self, bundle_dir: str | Path) -> Any:
        """Construct and load Concrete's ``FHEModelServer`` for a bundle."""
        from concrete.ml.deployment import FHEModelServer

        server = FHEModelServer(str(bundle_dir))
        server.load()
        return server

    def evaluate_server(
        self, server: Any, evaluation_keys: Any, payloads: list[bytes]
    ) -> list[bytes]:
        """Run one Concrete server over serialized payloads."""
        outputs: list[bytes] = []
        for payload in payloads:
            result = server.run(payload, evaluation_keys)
            if not isinstance(result, (bytes, bytearray)):
                raise BackendError(
                    f"FHEModelServer.run returned {type(result).__name__}, not serialized bytes"
                )
            outputs.append(bytes(result))
        return outputs

    def deserialize_evaluation_keys(self, serialized: bytes) -> Any:
        """Deserialize public evaluation-key bytes into Concrete's object."""
        from concrete.fhe import EvaluationKeys

        return EvaluationKeys.deserialize(serialized)

    def save_estimator_artifacts(self, estimator: Any, export_dir: str | Path) -> dict[str, Path]:
        """Write ``client.zip``/``server.zip`` for a compiled Concrete estimator."""
        from concrete.ml.deployment import FHEModelDev

        directory = Path(export_dir)
        directory.mkdir(parents=True, exist_ok=True)
        FHEModelDev(str(directory), model=estimator).save()
        return {
            "client.zip": directory / "client.zip",
            "server.zip": directory / "server.zip",
        }

    # ------------------------------------------------------------- high level
    def _require_backend(self, material_or_batch: Any) -> None:
        backend = getattr(material_or_batch, "backend", None)
        if backend != self.name:
            raise BackendError(
                f"object belongs to backend {backend!r}, expected {self.name!r}"
            )

    def _client_for(self, keys: KeyMaterial) -> Any:
        self._require_backend(keys)
        if keys.private is not None:
            return keys.private
        from hesurrogate.runtime.client import HEModelClient

        metadata = dict(keys.metadata)
        bundle_dir = metadata.get("bundle_dir")
        if not bundle_dir:
            raise KeyMaterialError(
                "key material has no bundle_dir metadata; cannot rebuild the Concrete client"
            )
        key_dir = metadata.get("key_dir")
        key_storage = metadata.get("key_storage", self.key_storage)
        client = HEModelClient(
            bundle_dir,
            key_dir=key_dir,
            max_rows=self.max_rows,
            key_storage=key_storage,
            kek_provider=self.kek_provider,
            kek=self.kek,
            key_passphrase=self.key_passphrase,
        )
        keys.private = client
        return client

    def generate_key_material(self, request: KeyRequest) -> KeyMaterial:
        """Generate client keys for a compiled bundle (single-key only).

        ``request.context`` must carry ``bundle_dir`` (or a :class:`CompiledCircuit`)
        and may carry ``key_dir``. ``request.options`` may carry ``key_storage``,
        ``force`` and client keystore KEK options.
        """
        self.validate_policy(self.policy)
        self.policy.check_key_request(request, self.capabilities())
        if request.participants != 1 or request.threshold not in (None, 1):
            raise BackendNotSupportedError(
                "ConcreteMLBackend is single-key TFHE: threshold deals / DKG are not "
                "supported"
            )
        context = request.context or {}
        options = dict(request.options or {})
        circuit = context.get("circuit")
        bundle_dir = context.get("bundle_dir")
        if bundle_dir is None and isinstance(circuit, CompiledCircuit):
            bundle_dir = circuit.bundle_dir
        if bundle_dir is None:
            raise KeyRequestError(
                "KeyRequest.context needs bundle_dir or a compiled circuit with a bundle_dir"
            )
        bundle_path = Path(bundle_dir)
        if not bundle_path.is_dir():
            raise BackendError(f"bundle directory does not exist: {bundle_path}")
        key_dir = context.get("key_dir") or bundle_path.with_name(
            f"{bundle_path.name}.client-keys"
        )
        key_storage = str(options.get("key_storage", self.key_storage))
        if key_storage == "plaintext" and not self.policy.allow_plaintext_key_storage:
            from hesurrogate.backends.policy import KeyPolicyError

            raise KeyPolicyError(
                "policy forbids plaintext key storage; use key_storage='encrypted'"
            )
        from hesurrogate.runtime.client import HEModelClient

        client = HEModelClient(
            bundle_path,
            key_dir=key_dir,
            max_rows=self.max_rows,
            key_storage=key_storage,
            kek_provider=options.get("kek_provider", self.kek_provider),
            kek=options.get("kek", self.kek),
            key_passphrase=options.get("key_passphrase", self.key_passphrase),
        )
        client.generate_keys(force=bool(options.get("force", False)))
        evaluation_keys = client.evaluation_keys()
        key_set_id = client.key_set_id
        if not key_set_id:
            raise BackendError("Concrete key generation produced no key_set_id")
        metadata = {
            "bundle_dir": str(bundle_path),
            "key_dir": str(Path(key_dir)),
            "key_set_id": key_set_id,
            "key_storage": client.key_storage,
            "task_name": client.task_name,
            "model_version": client.model_version,
            "client_specs_sha256": client.client_specs_sha256,
        }
        return KeyMaterial(
            backend=self.name,
            key_id=key_set_id,
            public_key=evaluation_keys,
            metadata=metadata,
            private=client,
        )

    def serialize_key_material(
        self, keys: KeyMaterial, *, include_secret: bool = False
    ) -> bytes:
        """Serialize public key material as JSON bytes.

        Concrete's private key stays in the client's encrypted keystore; requesting
        ``include_secret=True`` is refused.
        """
        self._require_backend(keys)
        if include_secret:
            raise BackendNotSupportedError(
                "ConcreteMLBackend cannot serialize the private key: it stays in the client "
                "keystore (key_dir, AES-GCM envelope). Use key_storage= with a KEK instead."
            )
        if not isinstance(keys.public_key, (bytes, bytearray)) or not keys.key_id:
            raise KeyMaterialError("key material needs a key_id and public_key bytes")
        payload = {
            "schema": KEY_MATERIAL_SCHEMA,
            "backend": self.name,
            "key_id": str(keys.key_id),
            "public_key": base64.b64encode(bytes(keys.public_key)).decode("ascii"),
            "metadata": dict(keys.metadata),
        }
        try:
            return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        except TypeError as error:
            raise KeyMaterialError(
                f"key material metadata is not JSON-safe: {error}"
            ) from error

    def deserialize_key_material(self, blob: bytes) -> KeyMaterial:
        """Reconstruct public key material from :meth:`serialize_key_material` bytes."""
        try:
            payload = json.loads(bytes(blob).decode("utf-8"))
        except Exception as error:
            raise KeyMaterialError("key material is not valid JSON bytes") from error
        if not isinstance(payload, dict) or set(payload) != _MATERIAL_KEYS:
            raise KeyMaterialError(
                f"key material must have exactly keys {sorted(_MATERIAL_KEYS)}"
            )
        if payload.get("schema") != KEY_MATERIAL_SCHEMA:
            raise KeyMaterialError("key material has an unexpected schema")
        if payload.get("backend") != self.name:
            raise KeyMaterialError(
                f"key material belongs to backend {payload.get('backend')!r}, "
                f"expected {self.name!r}"
            )
        key_id = payload.get("key_id")
        if not isinstance(key_id, str) or not key_id:
            raise KeyMaterialError("key material key_id must be a non-empty string")
        try:
            public_key = base64.b64decode(str(payload.get("public_key")), validate=True)
        except Exception as error:
            raise KeyMaterialError("key material public_key is not valid base64") from error
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise KeyMaterialError("key material metadata must be an object")
        return KeyMaterial(
            backend=self.name,
            key_id=key_id,
            public_key=public_key,
            metadata=dict(metadata),
            secret_key=None,
            private=None,
        )

    def compile_circuit(self, request: CompileRequest) -> CompiledCircuit:
        """Compile a fitted ``SplitFHEPipeline`` and write a temporary ``.hebundle``.

        ``request.options`` recognizes ``task_name``, ``metrics``, ``bundle_dir``
        (destination; when omitted a temporary directory is created and removed by
        :meth:`CompiledCircuit.close`) and ``compile_kwargs`` forwarded to
        ``pipeline.compile``.
        """
        model = request.model
        if not hasattr(model, "compile") or not hasattr(model, "fhe_estimator"):
            raise CompileError(
                "ConcreteMLBackend.compile_circuit expects a fitted SplitFHEPipeline"
            )
        compile_kwargs = dict(request.options.get("compile_kwargs") or {})
        model.compile(request.X_calibration, **compile_kwargs)
        from hesurrogate.bundle.he_bundle import HEModelBundle

        task_name = str(request.options.get("task_name") or "backend-model")
        metrics = dict(request.options.get("metrics") or {})
        destination_option = request.options.get("bundle_dir")
        cleanup_path: Path | None = None
        if destination_option is None:
            cleanup_path = Path(tempfile.mkdtemp(prefix="hesurrogate-backend-"))
            bundle_path = cleanup_path / "model.hebundle"
        else:
            bundle_path = Path(destination_option)
            if bundle_path.exists():
                raise BackendError(f"bundle destination already exists: {bundle_path}")
            bundle_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = HEModelBundle(
            pipeline=model,
            task_name=task_name,
            metrics=metrics,
            known_gaps=[
                "compiled via ConcreteMLBackend.compile_circuit; scores are simulated "
                "or plaintext unless separately verified encrypted"
            ],
        )
        try:
            bundle.save(bundle_path)
        except Exception:
            if cleanup_path is not None:
                shutil.rmtree(cleanup_path, ignore_errors=True)
            raise
        summary = model.fhe_summary() if hasattr(model, "fhe_summary") else {}
        metadata = {
            "task_name": task_name,
            "n_features_client": int(getattr(model, "n_features_client_", 0)),
            "n_features_transformed": int(getattr(model, "n_features_transformed_", 0)),
            "calibration_fingerprint": getattr(model, "calibration_fingerprint_", None),
            "ciphertext_format": self.ciphertext_format,
            "fhe_summary": summary if isinstance(summary, dict) else {},
        }
        return CompiledCircuit(
            backend=self.name,
            handle=model,
            bundle_dir=bundle_path,
            metadata=metadata,
            cleanup_path=cleanup_path,
        )

    def save_circuit(self, circuit: CompiledCircuit, path: str | Path) -> Path:
        """Copy a compiled circuit's bundle directory to ``path``."""
        self._require_backend(circuit)
        if circuit.bundle_dir is None:
            raise BackendError("compiled circuit has no bundle directory")
        destination = Path(path)
        if destination.exists():
            raise BackendError(f"circuit destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(circuit.bundle_dir, destination)
        return destination

    def load_circuit(self, source: str | Path) -> CompiledCircuit:
        """Load a persisted ``.hebundle`` directory without loading its circuit."""
        path = Path(source)
        if not path.is_dir():
            raise BackendError(f"circuit source is not a bundle directory: {path}")
        try:
            from hesurrogate.bundle.he_bundle import load_he_bundle

            bundle = load_he_bundle(path, verify=True)
        except Exception as error:
            raise BackendError(f"could not load circuit bundle {path}: {error}") from error
        metadata = {
            "task_name": bundle.task_name,
            "model_version": bundle.model_version,
            "estimator": bundle.estimator_name,
            "ciphertext_format": self.ciphertext_format,
            "artifact_bytes": {
                "client.zip": (path / "client.zip").stat().st_size
                if (path / "client.zip").is_file()
                else None,
                "server.zip": (path / "server.zip").stat().st_size
                if (path / "server.zip").is_file()
                else None,
            },
        }
        return CompiledCircuit(
            backend=self.name,
            handle=bundle,
            bundle_dir=path,
            metadata=metadata,
        )

    def encrypt(self, keys: KeyMaterial, values: Any) -> CiphertextBatch:
        """Encrypt raw client features through the bundle preprocessor + circuit."""
        client = self._client_for(keys)
        request = client.prepare_request(values)
        return CiphertextBatch(
            backend=self.name,
            payloads=list(request.payloads),
            public_key=request.evaluation_keys,
            metadata={
                "n_rows": request.n_rows,
                "fingerprint": request.fingerprint,
                "key_set_id": client.key_set_id,
                "task_name": request.task_name,
                "model_version": request.model_version,
            },
        )

    def evaluate(
        self, circuit: CompiledCircuit, ciphertexts: CiphertextBatch
    ) -> CiphertextBatch:
        """Evaluate the compiled circuit over serialized ciphertexts."""
        self._require_backend(circuit)
        self._require_backend(ciphertexts)
        if circuit.bundle_dir is None:
            raise BackendError("compiled circuit has no bundle directory")
        if not ciphertexts.public_key:
            raise BackendError(
                "ciphertext batch carries no public/evaluation key; encrypt with key "
                "material or attach public_key before evaluate()"
            )
        from hesurrogate.runtime.server import HEModelServer

        server = HEModelServer(circuit.bundle_dir)
        outputs = server.run(ciphertexts.public_key, ciphertexts.payloads)
        return CiphertextBatch(
            backend=self.name,
            payloads=outputs,
            public_key=None,
            metadata={"n_rows": len(outputs)},
        )

    def decrypt(self, keys: KeyMaterial, ciphertexts: CiphertextBatch) -> Any:
        """Decrypt and dequantise a response ciphertext batch."""
        self._require_backend(ciphertexts)
        payloads = [bytes(payload) for payload in ciphertexts.payloads]
        if not payloads:
            raise BackendError("cannot decrypt an empty ciphertext batch")
        client = self._client_for(keys)
        from hesurrogate.runtime.protocol import RemoteResponse

        return client.decrypt(RemoteResponse(tuple(payloads)), n_rows=len(payloads))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ConcreteMLBackend(ciphertext_format='concrete', policy={self.policy!r})"


class KeyRequestError(BackendError):
    """A :class:`KeyRequest` lacks context required by ConcreteMLBackend."""


class CompileError(BackendError):
    """A :class:`CompileRequest` is malformed for ConcreteMLBackend."""
