"""Encrypted federated aggregation over the OpenFHE threshold backend.

Side of the FHE boundary: **silos hold plaintext data and their own key share**; the
**aggregator receives only encrypted contributions and the public context**; the quorum
produces decryption shares and fuses them into the global parameters. No raw party data
or local model weights leave a silo in plaintext.

Supported contribution kinds:

``parameters``
    Flattened parameter vectors from ``linear`` (GLM) and ``torch_state`` (neural)
    model cards. The aggregator computes the encrypted weighted average with
    ``homomorphic_scale`` + ``homomorphic_add`` and the full quorum decrypts it into a
    global model card.
``predictions``
    Flattened local out-of-fold predictions (any model, including tree ensembles /
    XGBoost) encrypted under the shared public key. The aggregator averages them
    homomorphically and the quorum decrypts the global averaged predictions.

OpenFHE's Python bindings expose full-threshold collective decryption: every
participating silo contributes a decryption share (``threshold == participants``). This
module never silently accepts a smaller quorum; missing party shares raise
:class:`EncryptedAggregationError` from the backend call.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.backends import (
    BackendError,
    CiphertextBatch,
    KeyMaterial,
    KeyRequest,
    OpenFHEBackend,
)
from hesurrogate.federation.adapters import card_to_estimator
from hesurrogate.federation.model_card import ModelCard, validate_model_card

__all__ = [
    "AGGREGATE_SCHEMA",
    "CONTRIBUTION_SCHEMA",
    "EncryptedAggregate",
    "EncryptedAggregationError",
    "EncryptedAggregationResult",
    "EncryptedContribution",
    "EncryptedFederationAggregator",
    "EncryptedFederationSession",
    "aggregate_parameters",
    "aggregate_predictions",
    "combine_decryption_shares",
    "decryption_share",
    "decrypt_aggregated_parameters",
    "decrypt_aggregated_predictions",
    "encrypt_model_parameters",
    "encrypt_predictions",
    "flatten_model_card",
    "load_party_share",
    "predictions_from_flat",
    "reconstruct_model_card",
    "save_party_share",
]

CONTRIBUTION_SCHEMA = "hesurrogate-encrypted-federation-contribution/1"
AGGREGATE_SCHEMA = "hesurrogate-encrypted-federation-aggregate/1"
_CONTRIBUTION_KEYS = {
    "schema",
    "kind",
    "party_id",
    "key_id",
    "scheme",
    "payloads",
    "metadata",
}
_AGGREGATE_KEYS = {"schema", "kind", "key_id", "scheme", "payloads", "metadata"}


class EncryptedAggregationError(ValueError):
    """A refused encrypted federation operation (setup, schema, weights, quorum)."""


@dataclass
class EncryptedContribution:
    """One silo's encrypted upload (parameter vector or prediction vector)."""

    kind: str
    party_id: str
    key_id: str
    scheme: str
    payloads: list[bytes]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        """Serialize as a JSON envelope (base64 ciphertexts, no key material)."""
        if self.kind not in ("parameters", "predictions"):
            raise EncryptedAggregationError(f"unknown contribution kind {self.kind!r}")
        payload = {
            "schema": CONTRIBUTION_SCHEMA,
            "kind": self.kind,
            "party_id": self.party_id,
            "key_id": self.key_id,
            "scheme": self.scheme,
            "payloads": [base64.b64encode(p).decode("ascii") for p in self.payloads],
            "metadata": self.metadata,
        }
        try:
            return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        except TypeError as error:
            raise EncryptedAggregationError(
                f"contribution metadata is not JSON-safe: {error}"
            ) from error

    @classmethod
    def from_bytes(cls, blob: bytes) -> EncryptedContribution:
        """Parse and validate a contribution envelope."""
        try:
            payload = json.loads(bytes(blob).decode("utf-8"))
        except Exception as error:
            raise EncryptedAggregationError("contribution is not valid JSON bytes") from error
        if not isinstance(payload, dict) or set(payload) != _CONTRIBUTION_KEYS:
            raise EncryptedAggregationError(
                f"contribution must have exactly keys {sorted(_CONTRIBUTION_KEYS)}"
            )
        if payload.get("schema") != CONTRIBUTION_SCHEMA:
            raise EncryptedAggregationError("contribution has an unexpected schema")
        kind = payload.get("kind")
        if kind not in ("parameters", "predictions"):
            raise EncryptedAggregationError(
                f"contribution kind must be parameters or predictions, got {kind!r}"
            )
        party_id = payload.get("party_id")
        key_id = payload.get("key_id")
        if not isinstance(party_id, str) or not party_id:
            raise EncryptedAggregationError("contribution party_id must be a non-empty string")
        if not isinstance(key_id, str) or not key_id:
            raise EncryptedAggregationError("contribution key_id must be a non-empty string")
        if payload.get("scheme") not in ("CKKS", "BFV"):
            raise EncryptedAggregationError("contribution scheme must be CKKS or BFV")
        if not isinstance(payload.get("metadata"), dict):
            raise EncryptedAggregationError("contribution metadata must be an object")
        raw_payloads = payload.get("payloads")
        if not isinstance(raw_payloads, list) or not raw_payloads:
            raise EncryptedAggregationError("contribution carries no encrypted payloads")
        try:
            payloads = [base64.b64decode(str(item), validate=True) for item in raw_payloads]
        except Exception as error:
            raise EncryptedAggregationError(
                "contribution payloads are not valid base64"
            ) from error
        return cls(
            kind=str(kind),
            party_id=party_id,
            key_id=key_id,
            scheme=str(payload["scheme"]),
            payloads=payloads,
            metadata=dict(payload["metadata"]),
        )


@dataclass
class EncryptedAggregate:
    """Homomorphically aggregated ciphertexts plus public reconstruction metadata."""

    kind: str
    key_id: str
    scheme: str
    payloads: list[bytes]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        """Serialize the aggregate envelope (ciphertexts + public metadata)."""
        payload = {
            "schema": AGGREGATE_SCHEMA,
            "kind": self.kind,
            "key_id": self.key_id,
            "scheme": self.scheme,
            "payloads": [base64.b64encode(p).decode("ascii") for p in self.payloads],
            "metadata": self.metadata,
        }
        try:
            return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        except TypeError as error:
            raise EncryptedAggregationError(
                f"aggregate metadata is not JSON-safe: {error}"
            ) from error

    @classmethod
    def from_bytes(cls, blob: bytes) -> EncryptedAggregate:
        """Parse and validate an aggregate envelope."""
        try:
            payload = json.loads(bytes(blob).decode("utf-8"))
        except Exception as error:
            raise EncryptedAggregationError("aggregate is not valid JSON bytes") from error
        if not isinstance(payload, dict) or set(payload) != _AGGREGATE_KEYS:
            raise EncryptedAggregationError(
                f"aggregate must have exactly keys {sorted(_AGGREGATE_KEYS)}"
            )
        if payload.get("schema") != AGGREGATE_SCHEMA:
            raise EncryptedAggregationError("aggregate has an unexpected schema")
        kind = payload.get("kind")
        if kind not in ("parameters", "predictions"):
            raise EncryptedAggregationError(f"unknown aggregate kind {kind!r}")
        if payload.get("scheme") not in ("CKKS", "BFV"):
            raise EncryptedAggregationError("aggregate scheme must be CKKS or BFV")
        if not isinstance(payload.get("metadata"), dict):
            raise EncryptedAggregationError("aggregate metadata must be an object")
        raw_payloads = payload.get("payloads")
        if not isinstance(raw_payloads, list) or not raw_payloads:
            raise EncryptedAggregationError("aggregate carries no encrypted payloads")
        try:
            payloads = [base64.b64decode(str(item), validate=True) for item in raw_payloads]
        except Exception as error:
            raise EncryptedAggregationError("aggregate payloads are not valid base64") from error
        return cls(
            kind=str(kind),
            key_id=str(payload.get("key_id") or ""),
            scheme=str(payload["scheme"]),
            payloads=payloads,
            metadata=dict(payload["metadata"]),
        )


@dataclass
class EncryptedAggregationResult:
    """Decrypted global model plus provenance for one encrypted aggregation."""

    card: ModelCard
    estimator: Any
    party_ids: list[str]
    weights: list[float]
    key_id: str
    scheme: str
    plaintext_vector: np.ndarray
    details: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ parameter codec
def flatten_model_card(card: ModelCard) -> tuple[np.ndarray, dict[str, Any]]:
    """Flatten a linear/torch_state card into one deterministic float64 vector + layout.

    ``classes`` (labels) are kept in the public layout metadata, not encrypted.
    """
    if not isinstance(card, ModelCard):
        raise EncryptedAggregationError(
            f"expected ModelCard, got {type(card).__name__}"
        )
    try:
        validate_model_card(card)
    except Exception as error:
        raise EncryptedAggregationError(f"invalid model card: {error}") from error
    if card.family not in ("linear", "torch_state"):
        raise EncryptedAggregationError(
            f"family {card.family!r} has no averageable parameter vector; use encrypted "
            "out-of-fold predictions (encrypt_predictions) for tree/XGBoost models"
        )
    keys = [key for key in sorted(card.arrays) if key != "classes"]
    if not keys:
        raise EncryptedAggregationError("model card has no parameter arrays to encrypt")
    entries: list[dict[str, Any]] = []
    pieces: list[np.ndarray] = []
    for key in keys:
        array = np.asarray(card.arrays[key])
        if array.dtype.kind not in "iuf":
            raise EncryptedAggregationError(
                f"array {key!r} has dtype {array.dtype}; only numeric arrays are encryptable"
            )
        flat = np.nan_to_num(array.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if not np.all(np.isfinite(flat)):
            raise EncryptedAggregationError(f"array {key!r} contains non-finite values")
        entries.append({"key": key, "shape": list(array.shape), "dtype": str(array.dtype)})
        pieces.append(flat.ravel())
    flat_vector = np.concatenate(pieces)
    classes = card.arrays.get("classes")
    layout = {
        "family": card.family,
        "feature_names": list(card.feature_names),
        "dtypes": list(card.dtypes),
        "hyperparams": copy.deepcopy(card.hyperparams),
        "entries": entries,
        "n_params": int(flat_vector.size),
        "classes": None if classes is None else np.asarray(classes).tolist(),
        "classes_dtype": None if classes is None else str(np.asarray(classes).dtype),
    }
    return flat_vector, layout


def reconstruct_model_card(
    aggregate: EncryptedAggregate,
    flat_vector: np.ndarray,
    *,
    party_id: str | None = None,
) -> ModelCard:
    """Rebuild the aggregated :class:`ModelCard` from a decrypted parameter vector."""
    if aggregate.kind != "parameters":
        raise EncryptedAggregationError(
            f"aggregate kind is {aggregate.kind!r}; cannot reconstruct parameters"
        )
    layout = aggregate.metadata.get("layout")
    if not isinstance(layout, dict):
        raise EncryptedAggregationError("aggregate metadata has no parameter layout")
    entries = layout.get("entries")
    if not isinstance(entries, list) or not entries:
        raise EncryptedAggregationError("aggregate layout has no entries")
    vector = np.asarray(flat_vector, dtype=np.float64).ravel()
    expected = int(layout.get("n_params", -1))
    if vector.size != expected:
        raise EncryptedAggregationError(
            f"decrypted vector has {vector.size} values, layout expects {expected}"
        )
    arrays: dict[str, np.ndarray] = {}
    offset = 0
    for entry in entries:
        key = str(entry["key"])
        shape = tuple(int(value) for value in entry["shape"])
        dtype = np.dtype(str(entry["dtype"]))
        size = int(np.prod(shape)) if shape else 1
        piece = vector[offset : offset + size].reshape(shape)
        arrays[key] = piece.astype(dtype, copy=False)
        offset += size
    if offset != vector.size:
        raise EncryptedAggregationError("layout entries do not cover the decrypted vector")
    classes = layout.get("classes")
    if classes is not None:
        arrays["classes"] = np.asarray(classes, dtype=np.dtype(str(layout.get("classes_dtype"))))
    hyperparams = copy.deepcopy(layout.get("hyperparams") or {})
    hyperparams["estimator"] = f"federated_encrypted_{aggregate.metadata.get('strategy', 'mean')}"
    hyperparams["n_parties"] = len(aggregate.metadata.get("party_ids") or [])
    hyperparams["weights"] = dict(aggregate.metadata.get("weights") or {})
    hyperparams["encryption"] = {
        "backend": "openfhe",
        "scheme": aggregate.scheme,
        "key_id": aggregate.key_id,
        "parties": list(aggregate.metadata.get("party_ids") or []),
        "weights": dict(aggregate.metadata.get("weights") or {}),
        "ciphertext_chunks": len(aggregate.payloads),
    }
    return ModelCard(
        family=str(layout["family"]),
        feature_names=list(layout["feature_names"]),
        dtypes=list(layout["dtypes"]),
        hyperparams=hyperparams,
        arrays=arrays,
        party_id=party_id or f"encrypted-{aggregate.key_id[:12]}",
    )


def predictions_from_flat(
    aggregate: EncryptedAggregate, flat_vector: np.ndarray
) -> np.ndarray:
    """Reshape a decrypted prediction vector according to its aggregate layout."""
    if aggregate.kind != "predictions":
        raise EncryptedAggregationError("aggregate kind is not predictions")
    shape = aggregate.metadata.get("shape")
    if not isinstance(shape, list):
        raise EncryptedAggregationError("aggregate metadata has no prediction shape")
    vector = np.asarray(flat_vector, dtype=np.float64).ravel()
    expected = int(aggregate.metadata.get("n_values", -1))
    if vector.size != expected:
        raise EncryptedAggregationError(
            f"decrypted predictions have {vector.size} values, expected {expected}"
        )
    return vector.reshape(tuple(int(value) for value in shape))


# --------------------------------------------------------------------- setup / keys
def _require_openfhe_backend(backend: OpenFHEBackend) -> None:
    if not isinstance(backend, OpenFHEBackend):
        raise EncryptedAggregationError(
            "encrypted federated aggregation requires an OpenFHEBackend instance"
        )


def _public_context_key_id(backend: OpenFHEBackend, public_context: bytes) -> tuple[str, dict]:
    try:
        payload = backend._parse_public_context(public_context)  # noqa: SLF001
    except Exception as error:
        raise EncryptedAggregationError(f"invalid public context: {error}") from error
    return str(payload["key_id"]), payload


def _configured_backend_for_share(material: KeyMaterial) -> OpenFHEBackend:
    config = material.metadata.get("config") if isinstance(material.metadata, dict) else None
    scheme = str(material.metadata.get("scheme") or "CKKS")
    backend = OpenFHEBackend(
        scheme=scheme,
        batch_size=int((config or {}).get("batch_size", 8)),
        multiplicative_depth=int((config or {}).get("multiplicative_depth", 1)),
        scaling_mod_size=int((config or {}).get("scaling_mod_size", 40)),
        first_mod_size=int((config or {}).get("first_mod_size", 50)),
        plaintext_modulus=int((config or {}).get("plaintext_modulus", 65537)),
    )
    return backend


def save_party_share(path: str | Path, material: KeyMaterial) -> Path:
    """Write one party's secret-bearing key material to ``path`` with mode 0600."""
    if not isinstance(material, KeyMaterial):
        raise EncryptedAggregationError("material must be a KeyMaterial")
    backend = _configured_backend_for_share(material)
    blob = backend.serialize_key_material(material, include_secret=True)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(blob)
        os.chmod(temp, 0o600)
        os.replace(temp, destination)
    except Exception:
        try:
            temp.unlink()
        except OSError:
            pass
        raise
    return destination


def load_party_share(path: str | Path) -> KeyMaterial:
    """Load one party's secret-bearing key material saved by :func:`save_party_share`."""
    source = Path(path)
    if not source.is_file():
        raise EncryptedAggregationError(f"party share file does not exist: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except Exception as error:
        raise EncryptedAggregationError(f"party share file is unreadable: {error}") from error
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise EncryptedAggregationError("party share file is not an OpenFHE key material")
    metadata = payload.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise EncryptedAggregationError("party share metadata is malformed")
    backend = OpenFHEBackend(
        scheme=str(metadata.get("scheme") or "CKKS"),
        batch_size=int((metadata.get("config") or {}).get("batch_size", 8)),
        multiplicative_depth=int((metadata.get("config") or {}).get("multiplicative_depth", 1)),
    )
    try:
        material = backend.deserialize_key_material(source.read_bytes())
    except BackendError as error:
        raise EncryptedAggregationError(str(error)) from error
    if material.secret_key is None:
        raise EncryptedAggregationError("party share file carries no secret share")
    return material


class EncryptedFederationSession:
    """Local DKG session owning the party shares for an encrypted federation round.

    In a real deployment each silo keeps only its own :meth:`party_material`; the
    aggregator receives only :meth:`export_public_context`.
    """

    def __init__(
        self,
        backend: OpenFHEBackend,
        parties: Mapping[str, KeyMaterial],
        public_context: bytes,
        key_id: str,
    ) -> None:
        _require_openfhe_backend(backend)
        self.backend = backend
        self._parties = dict(parties)
        self.public_context = bytes(public_context)
        self.key_id = key_id

    @classmethod
    def create(
        cls,
        party_ids: Sequence[str],
        *,
        scheme: str = "CKKS",
        batch_size: int = 16,
        multiplicative_depth: int = 1,
        policy: Any = None,
    ) -> EncryptedFederationSession:
        """Run OpenFHE DKG for ``party_ids`` and map sorted ids to party shares."""
        ids = [str(party_id) for party_id in party_ids]
        if len(ids) < 2:
            raise EncryptedAggregationError(
                "encrypted federation needs at least two participating silos"
            )
        if any(not party_id for party_id in ids):
            raise EncryptedAggregationError("party ids must be non-empty")
        if len(set(ids)) != len(ids):
            raise EncryptedAggregationError("party ids must be unique")
        ordered = sorted(ids)
        backend = OpenFHEBackend(
            scheme=scheme,
            batch_size=int(batch_size),
            multiplicative_depth=int(multiplicative_depth),
            policy=policy,
        )
        materials = backend.dkg_session(
            KeyRequest(participants=len(ordered), threshold=len(ordered))
        )
        mapping = {
            party_id: material
            for party_id, material in zip(ordered, materials, strict=True)
        }
        public_context = materials[0].public_key
        key_id = materials[0].key_id
        return cls(backend, mapping, public_context, key_id)

    @property
    def party_ids(self) -> list[str]:
        """Sorted participant ids."""
        return sorted(self._parties)

    @property
    def participants(self) -> int:
        """Number of silos holding DKG shares."""
        return len(self._parties)

    @property
    def scheme(self) -> str:
        """OpenFHE scheme of this session (``CKKS`` or ``BFV``)."""
        return self.backend.scheme

    def party_material(self, party_id: str) -> KeyMaterial:
        """The secret-bearing key material of one silo (never send this to the aggregator)."""
        if party_id not in self._parties:
            raise EncryptedAggregationError(f"unknown party_id {party_id!r}")
        return self._parties[party_id]

    def export_public_context(self) -> bytes:
        """The shared global public context (safe to give the aggregator)."""
        return self.public_context

    def save_party_share(self, party_id: str, path: str | Path) -> Path:
        """Persist one silo's key share (0600 file)."""
        return save_party_share(path, self.party_material(party_id))

    def save_public_context(self, path: str | Path) -> Path:
        """Persist the public context JSON bytes."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.public_context)
        os.chmod(destination, 0o644)
        return destination

    def make_aggregator(self) -> EncryptedFederationAggregator:
        """Build an aggregator view that holds only the public context."""
        return EncryptedFederationAggregator(
            self.backend,
            self.public_context,
            key_id=self.key_id,
            scheme=self.scheme,
        )

    # ------------------------------------------------------------- silo actions
    def encrypt_parameters(self, party_id: str, card: ModelCard) -> EncryptedContribution:
        """Encrypt one silo's linear/torch_state parameter vector under the shared key."""
        return encrypt_model_parameters(
            self.backend, self.party_material(party_id), card, party_id=party_id
        )

    def encrypt_predictions(
        self,
        party_id: str,
        predictions: Any,
        *,
        model_family: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EncryptedContribution:
        """Encrypt one silo's out-of-fold prediction vector under the shared key."""
        return encrypt_predictions(
            self.backend,
            self.party_material(party_id),
            predictions,
            party_id=party_id,
            model_family=model_family,
            metadata=metadata,
        )

    def decryption_share(self, party_id: str, aggregate: EncryptedAggregate) -> bytes:
        """Produce one silo's partial decryption share for ``aggregate``."""
        return decryption_share(self.backend, aggregate, self.party_material(party_id))

    def decrypt_parameters(
        self,
        aggregate: EncryptedAggregate,
        *,
        decryption_shares: Sequence[bytes] | None = None,
    ) -> EncryptedAggregationResult:
        """Collect/fuse shares and reconstruct the global model card + estimator."""
        if decryption_shares is None:
            decryption_shares = [
                self.decryption_share(party_id, aggregate) for party_id in self.party_ids
            ]
        vector = combine_decryption_shares(self.backend, aggregate, decryption_shares)
        card = reconstruct_model_card(aggregate, vector)
        return EncryptedAggregationResult(
            card=card,
            estimator=card_to_estimator(card),
            party_ids=list(aggregate.metadata.get("party_ids") or []),
            weights=[
                float((aggregate.metadata.get("weights") or {}).get(party_id, 0.0))
                for party_id in (aggregate.metadata.get("party_ids") or [])
            ],
            key_id=self.key_id,
            scheme=self.scheme,
            plaintext_vector=np.asarray(vector, dtype=np.float64),
            details={
                "family": card.family,
                "strategy": aggregate.metadata.get("strategy"),
                "ciphertext_chunks": len(aggregate.payloads),
                "key_id": self.key_id,
                "scheme": self.scheme,
            },
        )

    def decrypt_predictions(
        self,
        aggregate: EncryptedAggregate,
        *,
        decryption_shares: Sequence[bytes] | None = None,
    ) -> np.ndarray:
        """Collect/fuse shares and return the global averaged predictions."""
        if decryption_shares is None:
            decryption_shares = [
                self.decryption_share(party_id, aggregate) for party_id in self.party_ids
            ]
        vector = combine_decryption_shares(self.backend, aggregate, decryption_shares)
        return predictions_from_flat(aggregate, vector)


class EncryptedFederationAggregator:
    """Aggregator view holding only the public context and encrypted uploads."""

    def __init__(
        self,
        backend: OpenFHEBackend,
        public_context: bytes,
        *,
        key_id: str | None = None,
        scheme: str | None = None,
    ) -> None:
        _require_openfhe_backend(backend)
        envelope_key_id, envelope = _public_context_key_id(backend, public_context)
        if scheme is not None and str(scheme).upper() != str(envelope["scheme"]).upper():
            raise EncryptedAggregationError(
                f"aggregator scheme {scheme!r} does not match public context "
                f"{envelope['scheme']!r}"
            )
        if key_id is not None and key_id != envelope_key_id:
            raise EncryptedAggregationError(
                f"aggregator key_id {key_id!r} does not match public context "
                f"{envelope_key_id!r}"
            )
        self.backend = backend
        self.public_context = bytes(public_context)
        self.key_id = envelope_key_id
        self.scheme = str(envelope["scheme"])

    def aggregate_parameters(
        self,
        contributions: Sequence[EncryptedContribution],
        *,
        weights: Mapping[str, float] | Sequence[float] | None = None,
    ) -> EncryptedAggregate:
        """Homomorphically average encrypted parameter contributions."""
        return aggregate_parameters(
            self.backend, self.public_context, contributions, weights=weights
        )

    def aggregate_predictions(
        self,
        contributions: Sequence[EncryptedContribution],
        *,
        weights: Mapping[str, float] | Sequence[float] | None = None,
    ) -> EncryptedAggregate:
        """Homomorphically average encrypted prediction contributions."""
        return aggregate_predictions(
            self.backend, self.public_context, contributions, weights=weights
        )

    def combine_decryption_shares(
        self, aggregate: EncryptedAggregate, shares: Sequence[bytes]
    ) -> np.ndarray:
        """Fuse the parties' partial decryption shares into the flat vector."""
        return combine_decryption_shares(self.backend, aggregate, shares)


# --------------------------------------------------------------- encryption paths
def _pad_flat(vector: np.ndarray, batch_size: int) -> tuple[np.ndarray, int]:
    size = int(vector.size)
    chunks = int(math.ceil(size / batch_size)) if size else 0
    if chunks < 1:
        raise EncryptedAggregationError("cannot encrypt an empty vector")
    padded = np.zeros(chunks * batch_size, dtype=np.float64)
    padded[:size] = vector
    return padded.reshape(chunks, batch_size), chunks


def _require_scheme_values(backend: OpenFHEBackend, vector: np.ndarray) -> None:
    if backend.scheme == "BFV":
        if not np.all(np.isfinite(vector)):
            raise EncryptedAggregationError("BFV requires finite integer values")
        if not np.all(vector == np.floor(vector)):
            raise EncryptedAggregationError(
                "BFV parameter aggregation requires integer-valued model parameters; use "
                "scheme='CKKS' for real-valued weights"
            )


def encrypt_model_parameters(
    backend: OpenFHEBackend,
    key_material: KeyMaterial,
    card: ModelCard,
    *,
    party_id: str | None = None,
) -> EncryptedContribution:
    """Encrypt a linear/torch_state model card's parameters under the shared key."""
    _require_openfhe_backend(backend)
    resolved_party = party_id or card.party_id
    if not resolved_party:
        raise EncryptedAggregationError("party_id is required for an encrypted contribution")
    flat, layout = flatten_model_card(card)
    _require_scheme_values(backend, flat)
    chunks_array, _ = _pad_flat(flat, backend.batch_size)
    try:
        batch = backend.encrypt(key_material, chunks_array)
    except BackendError as error:
        raise EncryptedAggregationError(str(error)) from error
    metadata = {
        **layout,
        "row_width": backend.batch_size,
        "n_chunks": len(batch.payloads),
        "input_ndim": 2,
    }
    return EncryptedContribution(
        kind="parameters",
        party_id=resolved_party,
        key_id=key_material.key_id,
        scheme=backend.scheme,
        payloads=list(batch.payloads),
        metadata=metadata,
    )


def encrypt_predictions(
    backend: OpenFHEBackend,
    key_material: KeyMaterial,
    predictions: Any,
    *,
    party_id: str,
    model_family: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EncryptedContribution:
    """Encrypt local out-of-fold predictions (tree/XGBoost/any model) under the shared key."""
    _require_openfhe_backend(backend)
    if not party_id:
        raise EncryptedAggregationError("party_id is required")
    array = np.asarray(predictions, dtype=np.float64)
    if array.ndim not in (1, 2) or array.size == 0:
        raise EncryptedAggregationError(
            "predictions must be a non-empty 1-D or 2-D numeric array"
        )
    if backend.scheme == "CKKS" and not np.all(np.isfinite(array)):
        raise EncryptedAggregationError("CKKS predictions must be finite")
    if backend.scheme == "BFV" and (
        not np.all(np.isfinite(array)) or not np.all(array == np.floor(array))
    ):
        raise EncryptedAggregationError(
            "BFV prediction aggregation requires integer-valued predictions; use CKKS for "
            "probabilities"
        )
    flat = array.ravel()
    chunks_array, _ = _pad_flat(flat, backend.batch_size)
    try:
        batch = backend.encrypt(key_material, chunks_array)
    except BackendError as error:
        raise EncryptedAggregationError(str(error)) from error
    contribution_metadata = {
        "shape": list(array.shape),
        "n_values": int(flat.size),
        "row_width": backend.batch_size,
        "n_chunks": len(batch.payloads),
        "input_ndim": 2,
        "model_family": model_family,
        "extra": copy.deepcopy(metadata or {}),
    }
    return EncryptedContribution(
        kind="predictions",
        party_id=party_id,
        key_id=key_material.key_id,
        scheme=backend.scheme,
        payloads=list(batch.payloads),
        metadata=contribution_metadata,
    )


# ------------------------------------------------------------------- aggregation
def _coerce_contributions(
    contributions: Sequence[EncryptedContribution | bytes], kind: str
) -> list[EncryptedContribution]:
    parsed: list[EncryptedContribution] = []
    for item in contributions:
        contribution = (
            EncryptedContribution.from_bytes(item) if isinstance(item, (bytes, bytearray)) else item
        )
        if not isinstance(contribution, EncryptedContribution):
            raise EncryptedAggregationError(
                f"expected EncryptedContribution, got {type(item).__name__}"
            )
        if contribution.kind != kind:
            raise EncryptedAggregationError(
                f"expected {kind!r} contributions, got {contribution.kind!r}"
            )
        parsed.append(contribution)
    if len(parsed) < 2:
        raise EncryptedAggregationError(
            "encrypted aggregation needs at least two silo contributions"
        )
    return parsed


def _resolve_weights(
    party_ids: list[str], weights: Mapping[str, float] | Sequence[float] | None
) -> list[float]:
    if weights is None:
        return [1.0 / len(party_ids)] * len(party_ids)
    if isinstance(weights, Mapping):
        missing = sorted(set(party_ids) - set(weights))
        extra = sorted(set(weights) - set(party_ids))
        if missing or extra:
            raise EncryptedAggregationError(
                f"weights must cover exactly the aggregation parties; missing={missing} "
                f"unknown={extra}"
            )
        raw = [weights[party_id] for party_id in party_ids]
    else:
        raw = list(weights)
        if len(raw) != len(party_ids):
            raise EncryptedAggregationError(
                f"weights sequence has {len(raw)} entries for {len(party_ids)} parties"
            )
    values: list[float] = []
    for party_id, value in zip(party_ids, raw, strict=True):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise EncryptedAggregationError(
                f"weight for party {party_id!r} must be numeric, got {value!r}"
            )
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise EncryptedAggregationError(
                f"weight for party {party_id!r} must be finite and positive, got {value!r}"
            )
        values.append(number)
    total = sum(values)
    return [value / total for value in values]


def _aggregate_common(
    backend: OpenFHEBackend,
    public_context: bytes,
    contributions: Sequence[EncryptedContribution | bytes],
    *,
    kind: str,
    weights: Mapping[str, float] | Sequence[float] | None,
    validate_layout: Any,
) -> EncryptedAggregate:
    _require_openfhe_backend(backend)
    envelope_key_id, envelope = _public_context_key_id(backend, public_context)
    if str(envelope["scheme"]).upper() != backend.scheme.upper():
        raise EncryptedAggregationError(
            f"public context scheme {envelope['scheme']!r} does not match backend "
            f"{backend.scheme!r}"
        )
    parsed = _coerce_contributions(contributions, kind)
    ordered = sorted(parsed, key=lambda item: item.party_id)
    party_ids = [item.party_id for item in ordered]
    if len(set(party_ids)) != len(party_ids):
        raise EncryptedAggregationError(
            f"duplicate party_id in contributions: {party_ids}; party ids must be unique"
        )
    row_width = int(getattr(backend, "batch_size", 0))
    for item in ordered:
        if item.key_id != envelope_key_id:
            raise EncryptedAggregationError(
                f"party {item.party_id!r} contribution belongs to key_id {item.key_id!r}, "
                f"public context has {envelope_key_id!r}"
            )
        if item.scheme != backend.scheme:
            raise EncryptedAggregationError(
                f"party {item.party_id!r} contribution scheme {item.scheme!r} does not "
                f"match backend {backend.scheme!r}"
            )
        if int(item.metadata.get("row_width", -1)) != row_width:
            raise EncryptedAggregationError(
                f"party {item.party_id!r} contribution was encrypted with row_width "
                f"{item.metadata.get('row_width')!r}, aggregator batch_size is {row_width}"
            )
        if len(item.payloads) != int(item.metadata.get("n_chunks", -1)):
            raise EncryptedAggregationError(
                f"party {item.party_id!r} payload count disagrees with metadata n_chunks"
            )
    first = ordered[0]
    for item in ordered[1:]:
        validate_layout(first, item)
    normalized = _resolve_weights(party_ids, weights)
    weight_map = dict(zip(party_ids, normalized, strict=True))
    batches: list[CiphertextBatch] = []
    for item in ordered:
        batch = CiphertextBatch(
            backend="openfhe",
            payloads=list(item.payloads),
            public_key=bytes(public_context),
            metadata={
                "scheme": backend.scheme,
                "key_id": envelope_key_id,
                "n_values": row_width,
                "batch_size": row_width,
                "input_ndim": 2,
                "n_rows": len(item.payloads),
            },
        )
        try:
            batches.append(
                backend.homomorphic_scale(batch, weight_map[item.party_id])
            )
        except BackendError as error:
            raise EncryptedAggregationError(str(error)) from error
    try:
        aggregate_batch = backend.homomorphic_add(batches)
    except BackendError as error:
        raise EncryptedAggregationError(str(error)) from error
    strategy = "mean" if weights is None else "sample_weighted"
    if kind == "parameters":
        layout = copy.deepcopy(first.metadata)
        layout.pop("party_id", None)
        common_metadata = {
            "layout": layout,
            "n_values": int(first.metadata.get("n_params", 0)),
            "row_width": row_width,
            "n_chunks": len(aggregate_batch.payloads),
            "input_ndim": 2,
        }
    else:
        common_metadata = {
            "shape": list(first.metadata.get("shape") or []),
            "n_values": int(first.metadata.get("n_values", 0)),
            "row_width": row_width,
            "n_chunks": len(aggregate_batch.payloads),
            "input_ndim": 2,
            "model_family": first.metadata.get("model_family"),
        }
    metadata = {
        **common_metadata,
        "party_ids": party_ids,
        "weights": weight_map,
        "strategy": strategy,
        "backend": "openfhe",
        "scheme": backend.scheme,
        "key_id": envelope_key_id,
    }
    return EncryptedAggregate(
        kind=kind,
        key_id=envelope_key_id,
        scheme=backend.scheme,
        payloads=list(aggregate_batch.payloads),
        metadata=metadata,
    )


def aggregate_parameters(
    backend: OpenFHEBackend,
    public_context: bytes,
    contributions: Sequence[EncryptedContribution | bytes],
    *,
    weights: Mapping[str, float] | Sequence[float] | None = None,
) -> EncryptedAggregate:
    """Homomorphically compute the encrypted weighted average of parameter vectors."""
    def validate_layout(first: EncryptedContribution, other: EncryptedContribution) -> None:
        first_meta, other_meta = first.metadata, other.metadata
        for name in ("family", "entries", "n_params", "classes", "classes_dtype"):
            if first_meta.get(name) != other_meta.get(name):
                raise EncryptedAggregationError(
                    f"party {other.party_id!r} parameter layout field {name!r} differs "
                    f"from party {first.party_id!r}; encrypted averaging needs identical "
                    "model shapes and labels"
                )
        if list(first_meta.get("feature_names") or []) != list(
            other_meta.get("feature_names") or []
        ) or list(first_meta.get("dtypes") or []) != list(other_meta.get("dtypes") or []):
            raise EncryptedAggregationError(
                f"party {other.party_id!r} feature schema differs from party "
                f"{first.party_id!r}"
            )
        first_hp = first_meta.get("hyperparams") or {}
        other_hp = other_meta.get("hyperparams") or {}
        for name in ("task", "architecture"):
            if first_hp.get(name) != other_hp.get(name):
                raise EncryptedAggregationError(
                    f"party {other.party_id!r} hyperparams {name!r} differs from party "
                    f"{first.party_id!r}"
                )
        if int(first_meta.get("n_chunks", -1)) != int(other_meta.get("n_chunks", -1)):
            raise EncryptedAggregationError(
                "parties have different encrypted parameter chunk counts"
            )

    return _aggregate_common(
        backend,
        public_context,
        contributions,
        kind="parameters",
        weights=weights,
        validate_layout=validate_layout,
    )


def aggregate_predictions(
    backend: OpenFHEBackend,
    public_context: bytes,
    contributions: Sequence[EncryptedContribution | bytes],
    *,
    weights: Mapping[str, float] | Sequence[float] | None = None,
) -> EncryptedAggregate:
    """Homomorphically compute the encrypted weighted average of local predictions."""
    def validate_layout(first: EncryptedContribution, other: EncryptedContribution) -> None:
        for name in ("shape", "n_values", "n_chunks"):
            if first.metadata.get(name) != other.metadata.get(name):
                raise EncryptedAggregationError(
                    f"party {other.party_id!r} prediction field {name!r} differs from "
                    f"party {first.party_id!r}; encrypted prediction averaging needs "
                    "identical shapes"
                )

    return _aggregate_common(
        backend,
        public_context,
        contributions,
        kind="predictions",
        weights=weights,
        validate_layout=validate_layout,
    )


# -------------------------------------------------------------------- decryption
def _batch_with_context(
    backend: OpenFHEBackend, aggregate: EncryptedAggregate, public_context: bytes
) -> CiphertextBatch:
    envelope_key_id, envelope = _public_context_key_id(backend, public_context)
    if envelope_key_id != aggregate.key_id:
        raise EncryptedAggregationError(
            f"public context key_id {envelope_key_id!r} does not match aggregate "
            f"{aggregate.key_id!r}"
        )
    if str(envelope["scheme"]).upper() != backend.scheme.upper():
        raise EncryptedAggregationError("public context scheme does not match backend")
    row_width = int(aggregate.metadata.get("row_width", -1))
    if row_width < 1:
        raise EncryptedAggregationError("aggregate metadata has no valid row_width")
    if len(aggregate.payloads) != int(aggregate.metadata.get("n_chunks", -1)):
        raise EncryptedAggregationError("aggregate payload count disagrees with n_chunks")
    return CiphertextBatch(
        backend="openfhe",
        payloads=list(aggregate.payloads),
        public_key=bytes(public_context),
        metadata={
            "scheme": backend.scheme,
            "key_id": aggregate.key_id,
            "n_values": row_width,
            "batch_size": row_width,
            "input_ndim": 2,
            "n_rows": len(aggregate.payloads),
        },
    )


def decryption_share(
    backend: OpenFHEBackend,
    aggregate: EncryptedAggregate,
    party_material: KeyMaterial,
) -> bytes:
    """Produce one silo's decryption share for an encrypted aggregate."""
    _require_openfhe_backend(backend)
    if not isinstance(party_material, KeyMaterial):
        raise EncryptedAggregationError("party_material must be a KeyMaterial")
    if party_material.key_id != aggregate.key_id:
        raise EncryptedAggregationError(
            f"party key_id {party_material.key_id!r} does not match aggregate "
            f"{aggregate.key_id!r}"
        )
    try:
        payload = backend._parse_public_context(party_material.public_key)  # noqa: SLF001
    except Exception as error:
        raise EncryptedAggregationError(f"party public context is invalid: {error}") from error
    if payload.get("key_id") != aggregate.key_id:
        raise EncryptedAggregationError("party public context key_id mismatch")
    batch = _batch_with_context(backend, aggregate, party_material.public_key)
    try:
        return backend.threshold_decrypt_share(party_material, batch)
    except BackendError as error:
        raise EncryptedAggregationError(str(error)) from error


def combine_decryption_shares(
    backend: OpenFHEBackend,
    aggregate: EncryptedAggregate,
    shares: Sequence[bytes],
    *,
    public_context: bytes | None = None,
) -> np.ndarray:
    """Fuse the quorum's decryption shares and return the trimmed flat vector."""
    _require_openfhe_backend(backend)
    if not shares:
        raise EncryptedAggregationError("no decryption shares were provided")
    if public_context is not None:
        _batch_with_context(backend, aggregate, bytes(public_context))
    expected = int(
        aggregate.metadata.get(
            "participants", len(aggregate.metadata.get("party_ids") or [])
        )
    )
    if expected < 1:
        expected = len(aggregate.metadata.get("party_ids") or [])
    if len(shares) != expected:
        raise EncryptedAggregationError(
            f"OpenFHE full-threshold decryption needs all {expected} party shares; got "
            f"{len(shares)}"
        )
    try:
        values = backend.combine_decryption_shares(
            shares, context={"participants": expected}
        )
    except BackendError as error:
        raise EncryptedAggregationError(str(error)) from error
    flat = np.asarray(values, dtype=np.float64).ravel()
    n_values = int(aggregate.metadata.get("n_values", -1))
    if n_values < 0 or flat.size < n_values:
        raise EncryptedAggregationError(
            f"decrypted vector has {flat.size} values, metadata expects {n_values}"
        )
    return flat[:n_values]


def _party_shares_from_materials(
    backend: OpenFHEBackend,
    aggregate: EncryptedAggregate,
    party_materials: Mapping[str, KeyMaterial],
) -> list[bytes]:
    party_ids = list(aggregate.metadata.get("party_ids") or [])
    if set(party_materials) != set(party_ids):
        raise EncryptedAggregationError(
            "party_materials must provide exactly the aggregate parties: "
            f"expected {sorted(party_ids)}, got {sorted(party_materials)}"
        )
    return [
        decryption_share(backend, aggregate, party_materials[party_id])
        for party_id in sorted(party_ids)
    ]


def decrypt_aggregated_parameters(
    backend: OpenFHEBackend,
    aggregate: EncryptedAggregate,
    party_materials: Mapping[str, KeyMaterial],
) -> EncryptedAggregationResult:
    """Decrypt a parameter aggregate via all party shares and rebuild the global model."""
    if aggregate.kind != "parameters":
        raise EncryptedAggregationError(
            f"aggregate kind is {aggregate.kind!r}; expected parameters"
        )
    shares = _party_shares_from_materials(backend, aggregate, party_materials)
    vector = combine_decryption_shares(backend, aggregate, shares)
    card = reconstruct_model_card(aggregate, vector)
    party_ids = list(aggregate.metadata.get("party_ids") or [])
    weight_map = dict(aggregate.metadata.get("weights") or {})
    return EncryptedAggregationResult(
        card=card,
        estimator=card_to_estimator(card),
        party_ids=party_ids,
        weights=[float(weight_map.get(party_id, 0.0)) for party_id in party_ids],
        key_id=aggregate.key_id,
        scheme=aggregate.scheme,
        plaintext_vector=np.asarray(vector, dtype=np.float64),
        details={
            "family": card.family,
            "strategy": aggregate.metadata.get("strategy"),
            "ciphertext_chunks": len(aggregate.payloads),
            "key_id": aggregate.key_id,
            "scheme": aggregate.scheme,
        },
    )


def decrypt_aggregated_predictions(
    backend: OpenFHEBackend,
    aggregate: EncryptedAggregate,
    party_materials: Mapping[str, KeyMaterial],
) -> np.ndarray:
    """Decrypt a prediction aggregate via all party shares."""
    if aggregate.kind != "predictions":
        raise EncryptedAggregationError(
            f"aggregate kind is {aggregate.kind!r}; expected predictions"
        )
    shares = _party_shares_from_materials(backend, aggregate, party_materials)
    vector = combine_decryption_shares(backend, aggregate, shares)
    return predictions_from_flat(aggregate, vector)


def aggregate_fingerprint(aggregate: EncryptedAggregate) -> str:
    """SHA-256 over the aggregate's serialized envelope (public provenance digest)."""
    return hashlib.sha256(aggregate.to_bytes()).hexdigest()
