"""OpenFHE threshold CKKS/BFV implementation of :class:`CryptoBackend`.

The backend wraps OpenFHE's Python bindings lazily (``import openfhe`` inside methods;
``import hesurrogate`` and ``import hesurrogate.backends`` never load the native module).

Implemented operations:

* **Distributed key generation (DKG)** — sequential OpenFHE multiparty key generation
  (first party ``KeyGen``, later parties ``MultipartyKeyGen(previous_public_key)``);
  every party retains its own secret share and shares the final joined public key.
* **Shared public key export** — :meth:`export_public_context` returns a self-contained
  public context envelope (CryptoContext + joined PublicKey + parameters).
* **Homomorphic addition and scalar multiplication** — depth-0 addition and
  plaintext-scalar multiplication on CKKS (real vectors) or BFV (integer vectors).
* **Threshold collective decryption** — every party produces a partial decryption
  (:meth:`threshold_decrypt_share`) and :meth:`combine_decryption_shares` fuses a full
  set of party shares into plaintext.

OpenFHE's Python bindings expose *full-threshold* multiparty decryption: every party
share contributes to the fusion, and a subset of shares does not reconstruct the value.
A request with ``participants=n`` is therefore accepted only with ``threshold`` omitted
or equal to ``n``. Single-party keys use ordinary OpenFHE key generation.

Model circuit compilation/evaluation (scikit-learn pipelines) is not provided by this
backend; it is a threshold *vector* backend used for encrypted aggregation. Those
interface methods raise :class:`BackendNotSupportedError`.
"""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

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
from hesurrogate.backends.policy import KeyPolicy, KeyPolicyError

__all__ = [
    "KEY_MATERIAL_SCHEMA",
    "PUBLIC_CONTEXT_SCHEMA",
    "SHARE_SCHEMA",
    "OpenFHEBackend",
    "OpenFHEDGKSession",
]

KEY_MATERIAL_SCHEMA = "hesurrogate-openfhe-key-material/1"
PUBLIC_CONTEXT_SCHEMA = "hesurrogate-openfhe-public-context/1"
SHARE_SCHEMA = "hesurrogate-openfhe-decryption-share/1"

_KM_REQUIRED = {"schema", "backend", "key_id", "public_key", "metadata"}
_KM_ALLOWED = _KM_REQUIRED | {"secret_key"}
_PC_REQUIRED = {
    "schema",
    "backend",
    "scheme",
    "key_id",
    "config",
    "crypto_context",
    "public_key",
}
_SHARE_REQUIRED = {
    "schema",
    "backend",
    "key_id",
    "scheme",
    "participants",
    "threshold",
    "party_id",
    "lead",
    "n_values",
    "input_ndim",
    "n_rows",
    "crypto_context",
    "partials",
}


@dataclass
class OpenFHEDGKSession:
    """In-process handle holding every party's material after an OpenFHE DKG run."""

    parties: tuple[KeyMaterial, ...]


class OpenFHEBackend(CryptoBackend):
    """Threshold CKKS/BFV backend backed by OpenFHE's Python bindings.

    Args:
        scheme: ``"CKKS"`` (real vector weights; default) or ``"BFV"`` (exact integers).
        batch_size: Number of vector slots packed into each ciphertext.
        multiplicative_depth: CKKS/BFV multiplicative depth (one level is enough for
            one plaintext-scalar multiplication; chain scaling operations needs more).
        scaling_mod_size, first_mod_size: CKKS RNS parameters.
        plaintext_modulus: BFV plaintext modulus.
        policy: Key policy validated against this backend at construction.
    """

    name: ClassVar[str] = "openfhe"
    ciphertext_format: ClassVar[str | None] = "CKKS"
    optional_extra: ClassVar[str | None] = "openfhe"

    def __init__(
        self,
        *,
        scheme: str = "CKKS",
        batch_size: int = 8,
        multiplicative_depth: int = 1,
        scaling_mod_size: int = 40,
        first_mod_size: int = 50,
        plaintext_modulus: int = 65537,
        policy: KeyPolicy | None = None,
    ) -> None:
        normalized = str(scheme).upper()
        if normalized not in ("CKKS", "BFV"):
            raise BackendError(
                f"OpenFHEBackend scheme must be 'CKKS' or 'BFV'; got {scheme!r}"
            )
        if int(batch_size) < 1:
            raise BackendError("batch_size must be >= 1")
        if int(multiplicative_depth) < 0:
            raise BackendError("multiplicative_depth must be >= 0")
        self.scheme = normalized
        self.ciphertext_format = normalized
        self.batch_size = int(batch_size)
        self.multiplicative_depth = int(multiplicative_depth)
        self.scaling_mod_size = int(scaling_mod_size)
        self.first_mod_size = int(first_mod_size)
        self.plaintext_modulus = int(plaintext_modulus)
        self.policy = policy or KeyPolicy(backend=self.name)
        self.validate_policy(self.policy)

    # ---------------------------------------------------------------- metadata
    @classmethod
    def is_available(cls) -> bool:
        """Whether the optional ``openfhe`` wheel is importable (without importing it)."""
        import importlib.util

        try:
            return importlib.util.find_spec("openfhe") is not None
        except (ImportError, ValueError):
            return False

    def capabilities(self) -> BackendCapabilities:
        """CKKS/BFV capabilities: DKG, threshold collective decryption and aggregation."""
        return BackendCapabilities(
            name=self.name,
            ciphertext_formats=("CKKS", "BFV"),
            supports_simulation=False,
            supports_threshold=True,
            supports_dkg=True,
            supports_homomorphic_add=True,
            supports_homomorphic_scale=True,
            supports_reencryption=False,
            supports_encrypted_aggregation=True,
        )

    def validate_policy(self, policy: KeyPolicy) -> None:
        """Validate ``policy`` against backend name, formats, scheme and capabilities."""
        policy.validate_backend(self)
        if policy.ciphertext_format is not None and policy.ciphertext_format != self.scheme:
            raise KeyPolicyError(
                f"policy requires ciphertext_format {policy.ciphertext_format!r}, but "
                f"this OpenFHEBackend instance is configured for scheme {self.scheme!r}"
            )

    # ------------------------------------------------------------ lazy OpenFHE
    def _load_openfhe(self) -> Any:
        try:
            import openfhe
        except ImportError as error:
            raise BackendError(
                "OpenFHEBackend requires the optional 'openfhe' extra; install it with "
                "`pip install 'hesurrogate[openfhe]'`"
            ) from error
        return openfhe

    def _config(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "batch_size": self.batch_size,
            "multiplicative_depth": self.multiplicative_depth,
            "scaling_mod_size": self.scaling_mod_size,
            "first_mod_size": self.first_mod_size,
            "plaintext_modulus": self.plaintext_modulus,
        }

    def _new_context(self, fhe: Any, *, multiparty: bool) -> Any:
        if self.scheme == "CKKS":
            params = fhe.CCParamsCKKSRNS()
            params.SetScalingModSize(self.scaling_mod_size)
            params.SetFirstModSize(self.first_mod_size)
            params.SetMultiplicativeDepth(self.multiplicative_depth)
            params.SetBatchSize(self.batch_size)
            params.SetSecurityLevel(fhe.HEStd_128_classic)
            params.SetScalingTechnique(fhe.FLEXIBLEAUTO)
        else:
            params = fhe.CCParamsBFVRNS()
            params.SetPlaintextModulus(self.plaintext_modulus)
            params.SetBatchSize(self.batch_size)
            params.SetMultiplicativeDepth(self.multiplicative_depth)
            if multiparty:
                params.SetMultipartyMode(fhe.NOISE_FLOODING_MULTIPARTY)
        cc = fhe.GenCryptoContext(params)
        for feature in (
            fhe.PKE,
            fhe.KEYSWITCH,
            fhe.LEVELEDSHE,
            fhe.ADVANCEDSHE,
            fhe.MULTIPARTY,
        ):
            cc.Enable(feature)
        return cc

    def _enable_features(self, fhe: Any, cc: Any) -> None:
        for feature in (
            fhe.PKE,
            fhe.KEYSWITCH,
            fhe.LEVELEDSHE,
            fhe.ADVANCEDSHE,
            fhe.MULTIPARTY,
        ):
            cc.Enable(feature)

    # ----------------------------------------------------------- serialization
    @staticmethod
    def _b64(data: bytes) -> str:
        return base64.b64encode(bytes(data)).decode("ascii")

    @staticmethod
    def _unb64(text: Any, label: str) -> bytes:
        try:
            return base64.b64decode(str(text), validate=True)
        except Exception as error:
            raise KeyMaterialError(f"{label} is not valid base64") from error

    def _encode_public_context(
        self, fhe: Any, cc: Any, public_key: Any, *, key_id: str
    ) -> bytes:
        payload = {
            "schema": PUBLIC_CONTEXT_SCHEMA,
            "backend": self.name,
            "scheme": self.scheme,
            "key_id": key_id,
            "config": self._config(),
            "crypto_context": self._b64(fhe.Serialize(cc, fhe.BINARY)),
            "public_key": self._b64(fhe.Serialize(public_key, fhe.BINARY)),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _parse_public_context(self, blob: bytes) -> dict[str, Any]:
        try:
            payload = json.loads(bytes(blob).decode("utf-8"))
        except Exception as error:
            raise KeyMaterialError("public context is not valid JSON") from error
        if not isinstance(payload, dict) or set(payload) != _PC_REQUIRED:
            raise KeyMaterialError(
                f"public context must have exactly keys {sorted(_PC_REQUIRED)}"
            )
        if payload.get("schema") != PUBLIC_CONTEXT_SCHEMA:
            raise KeyMaterialError("public context has an unexpected schema")
        if payload.get("backend") != self.name:
            raise KeyMaterialError(
                f"public context belongs to backend {payload.get('backend')!r}, "
                f"expected {self.name!r}"
            )
        if payload.get("scheme") not in ("CKKS", "BFV"):
            raise KeyMaterialError("public context scheme must be CKKS or BFV")
        if not isinstance(payload.get("config"), dict):
            raise KeyMaterialError("public context config must be an object")
        if not isinstance(payload.get("key_id"), str) or not payload["key_id"]:
            raise KeyMaterialError("public context key_id must be a non-empty string")
        return payload

    def _decode_context_only(
        self, public_envelope: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any]]:
        fhe = self._load_openfhe()
        ctx_blob = self._unb64(public_envelope["crypto_context"], "crypto_context")
        try:
            cc = fhe.DeserializeCryptoContextString(ctx_blob, fhe.BINARY)
        except Exception as error:
            raise BackendError(f"could not deserialize OpenFHE context: {error}") from error
        self._enable_features(fhe, cc)
        return fhe, cc, public_envelope["config"]

    def _decode_public_context(
        self, blob: bytes
    ) -> tuple[Any, Any, Any, dict[str, Any], dict[str, Any]]:
        payload = self._parse_public_context(blob)
        fhe, cc, config = self._decode_context_only(payload)
        pub_blob = self._unb64(payload["public_key"], "public_key")
        try:
            public_key = fhe.DeserializePublicKeyString(pub_blob, fhe.BINARY)
        except Exception as error:
            raise BackendError(f"could not deserialize OpenFHE public key: {error}") from error
        return fhe, cc, public_key, config, payload

    def _require_backend(self, obj: Any) -> None:
        backend = getattr(obj, "backend", None)
        if backend != self.name:
            raise BackendError(
                f"object belongs to backend {backend!r}, expected {self.name!r}"
            )

    # ------------------------------------------------------------------- keys
    def _check_key_request(self, request: KeyRequest) -> tuple[int, int]:
        self.validate_policy(self.policy)
        self.policy.check_key_request(request, self.capabilities())
        participants = int(request.participants)
        threshold = participants if request.threshold is None else int(request.threshold)
        if participants == 1:
            if threshold not in (0, 1):
                raise BackendNotSupportedError(
                    "OpenFHE single-party key generation has no threshold; use "
                    "participants >= 2 for collective decryption"
                )
            return 1, 1
        if threshold != participants:
            raise BackendNotSupportedError(
                "OpenFHEBackend uses full-threshold collective decryption: threshold must "
                f"equal participants ({participants}); got threshold={threshold}. "
                "t-of-n decryption is not exposed by OpenFHE's Python bindings."
            )
        return participants, threshold

    def _single_key_material(self, fhe: Any) -> KeyMaterial:
        cc = self._new_context(fhe, multiparty=False)
        keypair = cc.KeyGen()
        if not keypair.good():
            raise BackendError("OpenFHE single-party key generation failed")
        key_id = uuid.uuid4().hex
        public_context = self._encode_public_context(
            fhe, cc, keypair.publicKey, key_id=key_id
        )
        secret_key = bytes(fhe.Serialize(keypair.secretKey, fhe.BINARY))
        metadata = {
            "scheme": self.scheme,
            "participants": 1,
            "threshold": 1,
            "party_id": 0,
            "lead": True,
            "config": self._config(),
        }
        return KeyMaterial(
            backend=self.name,
            key_id=key_id,
            public_key=public_context,
            metadata=metadata,
            secret_key=secret_key,
        )

    def dkg_session(self, request: KeyRequest) -> list[KeyMaterial]:
        """Run sequential OpenFHE multiparty DKG and return every party's material.

        All returned materials share one key id, one final joined public key and the
        same CryptoContext; each carries its own secret share and ``party_id``.
        """
        participants, threshold = self._check_key_request(request)
        fhe = self._load_openfhe()
        if participants == 1:
            return [self._single_key_material(fhe)]
        key_id = uuid.uuid4().hex
        cc = self._new_context(fhe, multiparty=True)
        keypairs = [cc.KeyGen()]
        for _ in range(1, participants):
            keypairs.append(cc.MultipartyKeyGen(keypairs[-1].publicKey))
        if not all(kp.good() for kp in keypairs):
            raise BackendError("OpenFHE multiparty key generation reported a bad keypair")
        joined_public_key = keypairs[-1].publicKey
        public_context = self._encode_public_context(
            fhe, cc, joined_public_key, key_id=key_id
        )
        materials: list[KeyMaterial] = []
        for party_id, keypair in enumerate(keypairs):
            secret_share = bytes(fhe.Serialize(keypair.secretKey, fhe.BINARY))
            metadata = {
                "scheme": self.scheme,
                "participants": participants,
                "threshold": threshold,
                "party_id": party_id,
                "lead": party_id == 0,
                "config": self._config(),
            }
            materials.append(
                KeyMaterial(
                    backend=self.name,
                    key_id=key_id,
                    public_key=public_context,
                    metadata=metadata,
                    secret_key=secret_share,
                )
            )
        return materials

    def generate_key_material(self, request: KeyRequest) -> KeyMaterial:
        """Generate a single-party key or run DKG and return the lead party material.

        For ``participants > 1`` the returned lead material carries the session's
        party materials in its opaque ``private`` attribute; use
        :meth:`dkg_party_materials` to retrieve all of them (or call
        :meth:`dkg_session` directly).
        """
        participants, _ = self._check_key_request(request)
        if participants == 1:
            fhe = self._load_openfhe()
            return self._single_key_material(fhe)
        parties = self.dkg_session(request)
        lead = parties[0]
        lead.private = OpenFHEDGKSession(parties=tuple(parties))
        return lead

    def dkg_party_materials(self, keys: KeyMaterial) -> list[KeyMaterial]:
        """Return all party materials stored in a DKG session from ``generate_key_material``."""
        self._require_backend(keys)
        if isinstance(keys.private, OpenFHEDGKSession):
            return list(keys.private.parties)
        if keys.secret_key is not None:
            return [keys]
        raise BackendError(
            "key material is neither a DKG session nor a party material with a secret share"
        )

    def serialize_key_material(
        self, keys: KeyMaterial, *, include_secret: bool = False
    ) -> bytes:
        """Serialize public key material; ``include_secret=True`` also serializes a secret share."""
        self._require_backend(keys)
        if not isinstance(keys.public_key, (bytes, bytearray)) or not keys.key_id:
            raise KeyMaterialError("key material needs a key_id and public_key bytes")
        payload: dict[str, Any] = {
            "schema": KEY_MATERIAL_SCHEMA,
            "backend": self.name,
            "key_id": str(keys.key_id),
            "public_key": self._b64(keys.public_key),
            "metadata": dict(keys.metadata),
        }
        if include_secret:
            if keys.secret_key is None:
                raise KeyMaterialError(
                    "key material has no secret share to serialize; this backend cannot "
                    "include a secret that is not present"
                )
            payload["secret_key"] = self._b64(keys.secret_key)
        try:
            return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        except TypeError as error:
            raise KeyMaterialError(
                f"key material metadata is not JSON-safe: {error}"
            ) from error

    def deserialize_key_material(self, blob: bytes) -> KeyMaterial:
        """Reconstruct public (or secret-bearing) key material from serialized bytes."""
        try:
            payload = json.loads(bytes(blob).decode("utf-8"))
        except Exception as error:
            raise KeyMaterialError("key material is not valid JSON bytes") from error
        if not isinstance(payload, dict):
            raise KeyMaterialError("key material must be a JSON object")
        keys_set = set(payload)
        if not _KM_REQUIRED.issubset(keys_set) or not keys_set.issubset(_KM_ALLOWED):
            raise KeyMaterialError(
                f"key material keys must be {sorted(_KM_REQUIRED)} plus optional secret_key"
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
        public_key = self._unb64(payload.get("public_key"), "public_key")
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise KeyMaterialError("key material metadata must be an object")
        secret_key = None
        if "secret_key" in payload:
            secret_key = self._unb64(payload["secret_key"], "secret_key")
        return KeyMaterial(
            backend=self.name,
            key_id=key_id,
            public_key=public_key,
            metadata=dict(metadata),
            secret_key=secret_key,
            private=None,
        )

    def export_public_context(self, keys: KeyMaterial) -> bytes:
        """Export the shared global public context (CryptoContext + joined PublicKey)."""
        self._require_backend(keys)
        self._parse_public_context(keys.public_key)
        return bytes(keys.public_key)

    # -------------------------------------------------------------- circuit ops
    def compile_circuit(self, request: CompileRequest) -> CompiledCircuit:
        """Not implemented: this backend provides threshold vector aggregation primitives."""
        raise BackendNotSupportedError(
            "OpenFHEBackend does not compile scikit-learn model circuits; use its "
            "threshold vector primitives (encrypt, homomorphic_add, homomorphic_scale, "
            "decrypt/threshold decryption)"
        )

    def save_circuit(self, circuit: CompiledCircuit, path: str | Path) -> Path:
        """Not implemented for this backend."""
        raise BackendNotSupportedError(
            "OpenFHEBackend does not persist model circuits"
        )

    def load_circuit(self, source: str | Path) -> CompiledCircuit:
        """Not implemented for this backend."""
        raise BackendNotSupportedError(
            "OpenFHEBackend does not load model circuits"
        )

    def evaluate(
        self, circuit: CompiledCircuit, ciphertexts: CiphertextBatch
    ) -> CiphertextBatch:
        """Not implemented: use :meth:`homomorphic_add` and :meth:`homomorphic_scale`."""
        raise BackendNotSupportedError(
            "OpenFHEBackend evaluates vector aggregation with homomorphic_add/"
            "homomorphic_scale, not a compiled model circuit"
        )

    # ------------------------------------------------------------- vector crypto
    def _coerce_rows(self, values: Any) -> tuple[list[np.ndarray], int]:
        array = np.asarray(values)
        if array.ndim == 1:
            rows = [array]
            input_ndim = 1
        elif array.ndim == 2:
            rows = [row for row in array]
            input_ndim = 2
        else:
            raise BackendError("OpenFHEBackend encrypt expects a 1-D or 2-D numeric array")
        if not rows or any(row.size == 0 for row in rows):
            raise BackendError("cannot encrypt an empty value batch")
        if array.dtype.kind not in "iuf":
            raise BackendError(
                f"OpenFHEBackend supports numeric real/integer arrays, got dtype {array.dtype}"
            )
        if any(row.size > self.batch_size for row in rows):
            raise BackendError(
                f"row has {max(row.size for row in rows)} values, larger than configured "
                f"batch_size={self.batch_size}"
            )
        if len({row.size for row in rows}) != 1:
            raise BackendError("all rows in one ciphertext batch must have the same width")
        return rows, input_ndim

    def _encode_plaintext(
        self, fhe: Any, cc: Any, values: Sequence[Any]
    ) -> Any:
        if self.scheme == "CKKS":
            try:
                return cc.MakeCKKSPackedPlaintext([float(value) for value in values])
            except Exception as error:
                raise BackendError(f"CKKS plaintext encoding failed: {error}") from error
        return cc.MakePackedPlaintext([int(value) for value in values])

    def _plaintext_values(
        self, plaintext: Any, n_values: int, scheme: str
    ) -> np.ndarray:
        plaintext.SetLength(n_values)
        if scheme == "CKKS":
            raw = np.asarray(plaintext.GetCKKSPackedValue()[:n_values])
            return np.asarray(np.real(raw), dtype=np.float64)
        return np.asarray(plaintext.GetPackedValue()[:n_values], dtype=np.float64)

    def encrypt(self, keys: KeyMaterial, values: Any) -> CiphertextBatch:
        """Encrypt a 1-D vector (one ciphertext) or 2-D row batch under ``keys.public_key``."""
        self._require_backend(keys)
        rows, input_ndim = self._coerce_rows(values)
        if self.scheme == "CKKS":
            for row in rows:
                if not np.all(np.isfinite(row.astype(np.float64))):
                    raise BackendError("CKKS encryption requires finite values")
        else:
            for row in rows:
                if not np.all(np.isfinite(row.astype(np.float64))):
                    raise BackendError("BFV encryption requires finite integer values")
                if not np.all(row.astype(np.float64) == np.floor(row.astype(np.float64))):
                    raise BackendError(
                        "BFV requires integer-valued plaintext vectors; use the CKKS scheme "
                        "for real-valued weights"
                    )
        fhe, cc, public_key, config, envelope = self._decode_public_context(keys.public_key)
        if config.get("scheme") != self.scheme:
            raise BackendError(
                f"key material scheme {config.get('scheme')!r} does not match backend "
                f"scheme {self.scheme!r}"
            )
        n_values = int(rows[0].size)
        payloads: list[bytes] = []
        for row in rows:
            plaintext = self._encode_plaintext(fhe, cc, row.tolist())
            ciphertext = cc.Encrypt(public_key, plaintext)
            payloads.append(bytes(fhe.Serialize(ciphertext, fhe.BINARY)))
        return CiphertextBatch(
            backend=self.name,
            payloads=payloads,
            public_key=bytes(keys.public_key),
            metadata={
                "scheme": self.scheme,
                "key_id": keys.key_id,
                "n_values": n_values,
                "batch_size": self.batch_size,
                "input_ndim": input_ndim,
                "n_rows": len(payloads),
            },
        )

    def _batch_metadata(self, batch: CiphertextBatch) -> dict[str, Any]:
        metadata = dict(batch.metadata)
        for field in ("scheme", "n_values", "input_ndim", "key_id"):
            if field not in metadata:
                raise BackendError(
                    f"ciphertext batch metadata is missing {field!r}; it was not produced "
                    "by OpenFHEBackend.encrypt"
                )
        if metadata["scheme"] != self.scheme:
            raise BackendError(
                f"ciphertext batch scheme {metadata['scheme']!r} does not match backend "
                f"scheme {self.scheme!r}"
            )
        return metadata

    def _homomorphic_binary_context(
        self, batches: Sequence[CiphertextBatch]
    ) -> tuple[dict[str, Any], bytes]:
        if not batches:
            raise BackendError("at least one ciphertext batch is required")
        for batch in batches:
            self._require_backend(batch)
        metadata = self._batch_metadata(batches[0])
        if not batches[0].public_key:
            raise BackendError("ciphertext batch carries no public context")
        public_key = bytes(batches[0].public_key)
        for batch in batches[1:]:
            other = self._batch_metadata(batch)
            if other["n_values"] != metadata["n_values"]:
                raise BackendError("all ciphertext batches must have the same vector width")
            if other["key_id"] != metadata["key_id"]:
                raise BackendError("ciphertext batches belong to different key ids")
            if other["scheme"] != metadata["scheme"]:
                raise BackendError("ciphertext batches use different schemes")
            if not batch.public_key or bytes(batch.public_key) != public_key:
                raise BackendError("ciphertext batches carry different public contexts")
            if batch.n_rows != batches[0].n_rows:
                raise BackendError("ciphertext batches must have the same number of rows")
        return metadata, public_key

    def homomorphic_add(
        self,
        ciphertexts: Sequence[CiphertextBatch],
        *,
        context: dict[str, Any] | None = None,
    ) -> CiphertextBatch:
        """Homomorphically sum ciphertext batches (depth 0; no evaluation keys needed)."""
        metadata, public_envelope = self._homomorphic_binary_context(ciphertexts)
        fhe, cc, _ = self._decode_context_only(self._parse_public_context(public_envelope))
        outputs: list[bytes] = []
        for row_index in range(ciphertexts[0].n_rows):
            total = None
            for batch in ciphertexts:
                ciphertext = fhe.DeserializeCiphertextString(
                    bytes(batch.payloads[row_index]), fhe.BINARY
                )
                total = ciphertext if total is None else cc.EvalAdd(total, ciphertext)
            outputs.append(bytes(fhe.Serialize(total, fhe.BINARY)))
        result_metadata = {
            "scheme": metadata["scheme"],
            "key_id": metadata["key_id"],
            "n_values": metadata["n_values"],
            "batch_size": self.batch_size,
            "input_ndim": metadata["input_ndim"],
            "n_rows": len(outputs),
        }
        return CiphertextBatch(
            backend=self.name,
            payloads=outputs,
            public_key=public_envelope,
            metadata=result_metadata,
        )

    def homomorphic_scale(
        self,
        ciphertexts: CiphertextBatch,
        scalar: float,
        *,
        context: dict[str, Any] | None = None,
    ) -> CiphertextBatch:
        """Multiply every ciphertext by a plaintext scalar (CKKS real or BFV integer)."""
        self._require_backend(ciphertexts)
        metadata = self._batch_metadata(ciphertexts)
        if not ciphertexts.public_key:
            raise BackendError("ciphertext batch carries no public context")
        if isinstance(scalar, bool) or not isinstance(scalar, (int, float, np.number)):
            raise BackendError("homomorphic_scale requires a numeric scalar")
        scalar_float = float(scalar)
        if not np.isfinite(scalar_float):
            raise BackendError("homomorphic_scale requires a finite scalar")
        if self.scheme == "BFV":
            if scalar_float != np.floor(scalar_float):
                raise BackendError(
                    "BFV plaintext scalar multiplication requires an integer scalar; "
                    "use CKKS for fractional weights"
                )
            encoded_scalar: Any = int(scalar_float)
        else:
            encoded_scalar = scalar_float
        public_envelope = bytes(ciphertexts.public_key)
        fhe, cc, _ = self._decode_context_only(self._parse_public_context(public_envelope))
        n_values = int(metadata["n_values"])
        scalar_plaintext = self._encode_plaintext(
            fhe, cc, [encoded_scalar] * n_values
        )
        outputs: list[bytes] = []
        for payload in ciphertexts.payloads:
            ciphertext = fhe.DeserializeCiphertextString(bytes(payload), fhe.BINARY)
            scaled = cc.EvalMult(ciphertext, scalar_plaintext)
            outputs.append(bytes(fhe.Serialize(scaled, fhe.BINARY)))
        result_metadata = {
            "scheme": metadata["scheme"],
            "key_id": metadata["key_id"],
            "n_values": n_values,
            "batch_size": self.batch_size,
            "input_ndim": metadata["input_ndim"],
            "n_rows": len(outputs),
            "scale": scalar_float,
        }
        return CiphertextBatch(
            backend=self.name,
            payloads=outputs,
            public_key=public_envelope,
            metadata=result_metadata,
        )

    # --------------------------------------------------------------- decryption
    def _shape_output(self, rows: list[np.ndarray], input_ndim: int) -> np.ndarray:
        stacked = np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float64)
        if input_ndim == 1 and stacked.shape[0] == 1:
            return stacked[0]
        return stacked

    def decrypt(self, keys: KeyMaterial, ciphertexts: CiphertextBatch) -> Any:
        """Decrypt a single-party ciphertext batch (multi-party keys need collective decryption)."""
        self._require_backend(keys)
        self._require_backend(ciphertexts)
        if not ciphertexts.payloads:
            raise BackendError("cannot decrypt an empty ciphertext batch")
        metadata = self._batch_metadata(ciphertexts)
        participants = int(keys.metadata.get("participants", 1))
        if participants > 1:
            raise BackendNotSupportedError(
                f"OpenFHE key material is a {participants}-party threshold key; a single "
                "secret share cannot decrypt. Use threshold_decrypt_share() on every party "
                "and combine_decryption_shares()."
            )
        if keys.secret_key is None:
            raise KeyMaterialError("key material has no secret key; cannot decrypt")
        fhe, cc, _, config, _ = self._decode_public_context(keys.public_key)
        secret_key = fhe.DeserializePrivateKeyString(bytes(keys.secret_key), fhe.BINARY)
        rows: list[np.ndarray] = []
        for payload in ciphertexts.payloads:
            ciphertext = fhe.DeserializeCiphertextString(bytes(payload), fhe.BINARY)
            plaintext = cc.Decrypt(ciphertext, secret_key)
            rows.append(self._plaintext_values(plaintext, int(metadata["n_values"]), self.scheme))
        return self._shape_output(rows, int(metadata["input_ndim"]))

    def threshold_decrypt_share(
        self, keys: KeyMaterial, ciphertexts: CiphertextBatch
    ) -> bytes:
        """Produce this party's partial decryption share for a ciphertext batch.

        Party 0 is the OpenFHE decryption lead (``MultipartyDecryptLead``); every other
        party uses ``MultipartyDecryptMain``. The returned bytes are a JSON self-contained
        share envelope; no secret key bytes are included.
        """
        self._require_backend(keys)
        self._require_backend(ciphertexts)
        if not ciphertexts.payloads:
            raise BackendError("cannot produce a decryption share for an empty batch")
        metadata = self._batch_metadata(ciphertexts)
        party_id = keys.metadata.get("party_id")
        participants = keys.metadata.get("participants")
        threshold = keys.metadata.get("threshold")
        if not isinstance(party_id, int) or not isinstance(participants, int):
            raise KeyMaterialError(
                "threshold_decrypt_share needs integer metadata party_id and participants"
            )
        if participants < 2:
            raise BackendNotSupportedError(
                "threshold_decrypt_share requires a multi-party key; use decrypt() for a "
                "single-party key"
            )
        if keys.secret_key is None:
            raise KeyMaterialError("key material has no secret share; cannot produce a share")
        public_payload = self._parse_public_context(keys.public_key)
        fhe, cc, _ = self._decode_context_only(public_payload)
        secret_share = fhe.DeserializePrivateKeyString(
            bytes(keys.secret_key), fhe.BINARY
        )
        partials: list[str] = []
        for payload in ciphertexts.payloads:
            ciphertext = fhe.DeserializeCiphertextString(bytes(payload), fhe.BINARY)
            if party_id == 0:
                partial_list = cc.MultipartyDecryptLead([ciphertext], secret_share)
            else:
                partial_list = cc.MultipartyDecryptMain([ciphertext], secret_share)
            if not partial_list:
                raise BackendError("OpenFHE returned no partial decryption ciphertext")
            partials.append(
                self._b64(bytes(fhe.Serialize(partial_list[0], fhe.BINARY)))
            )
        share = {
            "schema": SHARE_SCHEMA,
            "backend": self.name,
            "key_id": keys.key_id,
            "scheme": self.scheme,
            "participants": participants,
            "threshold": int(threshold if isinstance(threshold, int) else participants),
            "party_id": party_id,
            "lead": party_id == 0,
            "n_values": int(metadata["n_values"]),
            "input_ndim": int(metadata["input_ndim"]),
            "n_rows": len(ciphertexts.payloads),
            "crypto_context": public_payload["crypto_context"],
            "partials": partials,
        }
        return json.dumps(share, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def _parse_share(blob: bytes) -> dict[str, Any]:
        try:
            share = json.loads(bytes(blob).decode("utf-8"))
        except Exception as error:
            raise BackendError("decryption share is not valid JSON bytes") from error
        if not isinstance(share, dict) or set(share) != _SHARE_REQUIRED:
            raise BackendError(
                f"decryption share must have exactly keys {sorted(_SHARE_REQUIRED)}"
            )
        if share.get("schema") != SHARE_SCHEMA or share.get("backend") != "openfhe":
            raise BackendError("decryption share schema/backend is not OpenFHEBackend")
        if not isinstance(share.get("partials"), list) or not share["partials"]:
            raise BackendError("decryption share carries no partial ciphertexts")
        return share

    def combine_decryption_shares(
        self,
        shares: Sequence[bytes],
        *,
        context: dict[str, Any] | None = None,
    ) -> Any:
        """Fuse a full set of OpenFHE party decryption shares into plaintext."""
        if not shares:
            raise BackendError("at least one decryption share is required")
        parsed = [self._parse_share(share) for share in shares]
        first = parsed[0]
        participants = int(first["participants"])
        if participants < 2:
            raise BackendError("share metadata participants must be >= 2")
        if len(parsed) != participants:
            raise BackendNotSupportedError(
                "OpenFHEBackend collective decryption is full-threshold: "
                f"{participants} party shares are required, got {len(parsed)}. "
                "t-of-n quorum decryption is not exposed by OpenFHE's Python bindings."
            )
        if context is not None:
            expected = context.get("participants")
            if expected is not None and int(expected) != participants:
                raise BackendError(
                    f"context expects {expected} participants, shares carry {participants}"
                )
        key_id = first["key_id"]
        crypto_context = first["crypto_context"]
        n_values = int(first["n_values"])
        input_ndim = int(first["input_ndim"])
        n_rows = int(first["n_rows"])
        seen: set[int] = set()
        lead_share = None
        for share in parsed:
            if share["key_id"] != key_id:
                raise BackendError("decryption shares belong to different key ids")
            if share["scheme"] != self.scheme:
                raise BackendError(
                    f"share scheme {share['scheme']!r} does not match backend {self.scheme!r}"
                )
            if int(share["participants"]) != participants:
                raise BackendError("decryption shares disagree on the participant count")
            if (
                share["threshold"] != first["threshold"]
                or share["n_values"] != first["n_values"]
                or share["input_ndim"] != first["input_ndim"]
                or share["n_rows"] != first["n_rows"]
                or share["crypto_context"] != crypto_context
            ):
                raise BackendError("decryption shares have inconsistent metadata or context")
            party_id = int(share["party_id"])
            if party_id in seen:
                raise BackendError(f"duplicate decryption share for party_id={party_id}")
            seen.add(party_id)
            if bool(share["lead"]):
                if party_id != 0:
                    raise BackendError("only party_id 0 may be the decryption lead")
                if lead_share is not None:
                    raise BackendError("duplicate lead decryption share")
                lead_share = share
        if lead_share is None:
            raise BackendError("decryption shares contain no lead (party_id 0) share")
        if seen != set(range(participants)):
            raise BackendNotSupportedError(
                f"OpenFHEBackend collective decryption requires every party share "
                f"(expected party_ids 0..{participants - 1}, got {sorted(seen)})"
            )
        fhe = self._load_openfhe()
        try:
            cc = fhe.DeserializeCryptoContextString(
                base64.b64decode(crypto_context), fhe.BINARY
            )
        except Exception as error:
            raise BackendError(f"could not deserialize share crypto context: {error}") from error
        self._enable_features(fhe, cc)
        ordered = [lead_share] + [s for s in parsed if s is not lead_share]
        rows: list[np.ndarray] = []
        for row_index in range(n_rows):
            partials = []
            for share in ordered:
                if len(share["partials"]) != n_rows:
                    raise BackendError("decryption share partial count does not match n_rows")
                partials.append(
                    fhe.DeserializeCiphertextString(
                        base64.b64decode(share["partials"][row_index]), fhe.BINARY
                    )
                )
            fused = cc.MultipartyDecryptFusion(partials)
            rows.append(self._plaintext_values(fused, n_values, self.scheme))
        return self._shape_output(rows, input_ndim)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"OpenFHEBackend(scheme={self.scheme!r}, batch_size={self.batch_size})"
