"""Backend-agnostic cryptographic interface for HESurrogate.

The classes here let model serving, federation and future threshold backends speak
about key material, compiled circuits, ciphertext batches and decryption without
importing a particular FHE library at module import time.

Side of the FHE boundary: this module is **pure interface** — it imports neither
``concrete`` nor ``torch``. Concrete implementations live in backend modules
(``hesurrogate.backends.concrete_ml``) and import their FHE stack lazily.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

__all__ = [
    "BackendCapabilities",
    "BackendError",
    "BackendNotSupportedError",
    "CiphertextBatch",
    "CompileRequest",
    "CompiledCircuit",
    "CryptoBackend",
    "KeyMaterial",
    "KeyMaterialError",
    "KeyRequest",
]


class BackendError(RuntimeError):
    """Base error for an unusable backend operation or malformed backend object."""


class BackendNotSupportedError(BackendError):
    """The backend does not implement a requested capability (threshold, DKG, ...)."""


class KeyMaterialError(BackendError, ValueError):
    """Serialized key material is malformed, mismatched or missing."""


@dataclass(frozen=True)
class BackendCapabilities:
    """Static capabilities of a :class:`CryptoBackend` implementation.

    Attributes:
        name: Backend identifier (e.g. ``"concrete-ml"``).
        ciphertext_formats: Ciphertext formats the backend can compile/execute.
        supports_simulation: Whether circuits can be simulated in plaintext before
            encrypted execution (no cryptographic claim).
        supports_threshold: Shared/threshold key generation and collective decryption.
        supports_dkg: Distributed key generation across parties.
        supports_homomorphic_add: Addition of ciphertexts without decryption.
        supports_homomorphic_scale: Multiplication of a ciphertext by a plaintext scalar.
        supports_reencryption: Re-encryption under another public key.
        supports_encrypted_aggregation: Whether ciphertext-level weighted aggregation is
            supported end to end.
    """

    name: str
    ciphertext_formats: tuple[str, ...]
    supports_simulation: bool
    supports_threshold: bool = False
    supports_dkg: bool = False
    supports_homomorphic_add: bool = False
    supports_homomorphic_scale: bool = False
    supports_reencryption: bool = False
    supports_encrypted_aggregation: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe capability snapshot."""
        return {
            "name": self.name,
            "ciphertext_formats": list(self.ciphertext_formats),
            "supports_simulation": self.supports_simulation,
            "supports_threshold": self.supports_threshold,
            "supports_dkg": self.supports_dkg,
            "supports_homomorphic_add": self.supports_homomorphic_add,
            "supports_homomorphic_scale": self.supports_homomorphic_scale,
            "supports_reencryption": self.supports_reencryption,
            "supports_encrypted_aggregation": self.supports_encrypted_aggregation,
        }


@dataclass
class KeyRequest:
    """Parameters for generating backend key material.

    Attributes:
        participants: Number of key-owning parties (1 for single-key serving).
        threshold: Decryption threshold for threshold schemes (``None`` for single-key).
        context: Backend-specific operating context, e.g. ``{"bundle_dir": path,
            "key_dir": path}`` for a compiled Concrete ML bundle.
        options: Backend-specific generation options (e.g. ``key_storage``, ``force``).
    """

    participants: int = 1
    threshold: int | None = None
    context: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompileRequest:
    """Parameters for compiling a fitted model into a backend circuit.

    Attributes:
        model: A fitted model/pipeline understood by the backend (for
            :class:`~hesurrogate.backends.concrete_ml.ConcreteMLBackend`, a fitted
            :class:`~hesurrogate.core.split.SplitFHEPipeline`).
        X_calibration: Plaintext calibration rows defining the circuit's input bounds.
        options: Backend-specific options (``task_name``, ``bundle_dir``,
            ``compile_kwargs``, ...).
    """

    model: Any
    X_calibration: Any
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class KeyMaterial:
    """Generated keys plus their non-secret public descriptor.

    Attributes:
        backend: Backend name that created the material.
        key_id: Backend-specific key-set identifier.
        public_key: Serialized public/evaluation key material (safe to upload).
        metadata: Non-secret routing metadata (bundle/key directory, key-set id, ...).
        secret_key: Optional backend-agnostic secret bytes (e.g. a threshold share);
            ``None`` when the backend keeps the private key in its encrypted keystore.
        private: Opaque in-process backend handle (never serialized, excluded from repr).
    """

    backend: str
    key_id: str
    public_key: bytes
    metadata: dict[str, Any] = field(default_factory=dict)
    secret_key: bytes | None = None
    private: Any = field(default=None, repr=False, compare=False)


@dataclass
class CompiledCircuit:
    """A compiled backend circuit and the artifact directory backing it.

    Attributes:
        backend: Backend name that compiled/loaded the circuit.
        handle: Opaque in-process handle (pipeline, loaded bundle, ...).
        bundle_dir: Directory containing the serialized circuit artifacts.
        metadata: Non-secret circuit metadata (features, format, task name, ...).
        cleanup_path: Optional temporary directory removed by :meth:`close`.
    """

    backend: str
    handle: Any = field(default=None, repr=False, compare=False)
    bundle_dir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    cleanup_path: Path | None = field(default=None, repr=False, compare=False)

    def close(self) -> None:
        """Remove temporary artifact files created by ``compile_circuit``."""
        if self.cleanup_path is not None:
            import shutil

            shutil.rmtree(self.cleanup_path, ignore_errors=True)
            self.cleanup_path = None

    def __enter__(self) -> CompiledCircuit:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


@dataclass
class CiphertextBatch:
    """One batch of serialized ciphertexts plus optional public evaluation keys.

    Attributes:
        backend: Backend name that produced the batch.
        payloads: Serialized ciphertexts, one per row/value bundle.
        public_key: Serialized public/evaluation keys needed to evaluate the batch.
        metadata: Non-secret provenance (row count, fingerprint, key-set id, ...).
    """

    backend: str
    payloads: list[bytes]
    public_key: bytes | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        """Number of ciphertext payloads in this batch."""
        return len(self.payloads)


class CryptoBackend(ABC):
    """Backend-agnostic FHE crypto interface.

    Implementations cover key generation and serialization, circuit
    compilation/loading, encrypted evaluation and decryption. Optional
    multi-party/homomorphic operations default to
    :class:`BackendNotSupportedError`; capabilities advertise what is implemented.

    Side of the FHE boundary: backend methods operate on **keys, circuits and
    ciphertexts**; plaintext model inputs are accepted only by ``encrypt`` on the
    client side and returned only by ``decrypt`` on the client side.
    """

    name: ClassVar[str] = ""
    ciphertext_format: ClassVar[str | None] = None
    optional_extra: ClassVar[str | None] = None

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Whether this backend's optional cryptographic dependency is importable."""

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Backend capability snapshot."""

    @abstractmethod
    def validate_policy(self, policy: Any) -> None:
        """Raise when ``policy`` is incompatible with this backend."""

    # ------------------------------------------------------------------- keys
    @abstractmethod
    def generate_key_material(self, request: KeyRequest) -> KeyMaterial:
        """Generate key material according to ``request``."""

    @abstractmethod
    def serialize_key_material(
        self, keys: KeyMaterial, *, include_secret: bool = False
    ) -> bytes:
        """Serialize key material (public fields by default)."""

    @abstractmethod
    def deserialize_key_material(self, blob: bytes) -> KeyMaterial:
        """Reconstruct key material from :meth:`serialize_key_material` output."""

    def export_public_context(self, keys: KeyMaterial) -> bytes:
        """Public key material safe to share with evaluators (default: ``public_key``)."""
        return keys.public_key

    # ---------------------------------------------------------------- circuits
    @abstractmethod
    def compile_circuit(self, request: CompileRequest) -> CompiledCircuit:
        """Compile a fitted model with calibration data into a backend circuit."""

    @abstractmethod
    def save_circuit(self, circuit: CompiledCircuit, path: str | Path) -> Path:
        """Persist a compiled circuit to a destination directory."""

    @abstractmethod
    def load_circuit(self, source: str | Path) -> CompiledCircuit:
        """Load a persisted circuit from a directory path."""

    # ---------------------------------------------------------------- execution
    @abstractmethod
    def encrypt(self, keys: KeyMaterial, values: Any) -> CiphertextBatch:
        """Encrypt a plaintext value batch on the client side."""

    @abstractmethod
    def evaluate(
        self, circuit: CompiledCircuit, ciphertexts: CiphertextBatch
    ) -> CiphertextBatch:
        """Evaluate a compiled circuit over ciphertexts on the server side."""

    @abstractmethod
    def decrypt(self, keys: KeyMaterial, ciphertexts: CiphertextBatch) -> Any:
        """Decrypt a ciphertext batch on the client side."""

    # ------------------------------------------------- optional / multi-party
    def reencrypt(
        self,
        ciphertexts: CiphertextBatch,
        target_public_key: bytes,
        *,
        context: dict[str, Any] | None = None,
    ) -> CiphertextBatch:
        """Re-encrypt ciphertexts under another public key."""
        raise BackendNotSupportedError(
            f"{self.name} backend does not support re-encryption"
        )

    def homomorphic_add(
        self,
        ciphertexts: Sequence[CiphertextBatch],
        *,
        context: dict[str, Any] | None = None,
    ) -> CiphertextBatch:
        """Homomorphically add ciphertext batches."""
        raise BackendNotSupportedError(
            f"{self.name} backend does not support homomorphic addition"
        )

    def homomorphic_scale(
        self,
        ciphertexts: CiphertextBatch,
        scalar: float,
        *,
        context: dict[str, Any] | None = None,
    ) -> CiphertextBatch:
        """Homomorphically multiply ciphertexts by a plaintext scalar."""
        raise BackendNotSupportedError(
            f"{self.name} backend does not support homomorphic scalar multiplication"
        )

    def threshold_decrypt_share(
        self, keys: KeyMaterial, ciphertexts: CiphertextBatch
    ) -> bytes:
        """Produce one party's decryption share for threshold decryption."""
        raise BackendNotSupportedError(
            f"{self.name} backend does not support threshold decryption shares"
        )

    def combine_decryption_shares(
        self,
        shares: Sequence[bytes],
        *,
        context: dict[str, Any] | None = None,
    ) -> Any:
        """Combine a quorum of decryption shares into plaintext."""
        raise BackendNotSupportedError(
            f"{self.name} backend does not support threshold decryption"
        )
