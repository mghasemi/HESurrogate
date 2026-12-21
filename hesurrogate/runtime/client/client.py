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

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.bundle.he_bundle import manifest_path, verify_he_bundle
from hesurrogate.core.split import inputset_fingerprint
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
    "Transport",
]

#: Sends an encrypted request to the server and returns the framed response.
Transport = Callable[["EncryptedRequest"], Any]


class ClientError(RuntimeError):
    """Base class for client-side refusals (bad bundle, bad keys, bad schema)."""


class FeatureSchemaError(ClientError, ValueError):
    """The features do not match the schema the bundle was fitted on."""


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
    """

    def __init__(
        self,
        bundle: str | Path | Any,
        *,
        key_dir: str | Path | None = None,
        max_rows: int = 512,
        on_request: Callable[[dict[str, Any]], None] | None = None,
        on_response: Callable[[dict[str, Any]], None] | None = None,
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
        """Directory name of the generated key set, once keys exist."""
        if not self.key_dir.is_dir():
            return None
        entries = sorted(path.name for path in self.key_dir.iterdir() if path.is_dir())
        return entries[0] if entries else None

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
        }

    # ----------------------------------------------------------------------- keys
    def _cpu_client(self):
        if self._client is None:
            from concrete.ml.deployment import FHEModelClient

            client = FHEModelClient(str(self.bundle_dir), key_dir=str(self.key_dir))
            client.load()
            self._client = client
        return self._client

    def generate_keys(self, *, force: bool = False) -> Path:
        """Generate (or reuse) the private + evaluation key set on this machine.

        Args:
            force: Regenerate even when a key set exists. Every ciphertext encrypted
                with the previous private key becomes undecryptable, so this is opt-in.

        Returns:
            The key directory.
        """
        self.key_dir.mkdir(parents=True, exist_ok=True)
        self._cpu_client().generate_private_and_evaluation_keys(force=force)
        return self.key_dir

    def evaluation_keys(self) -> bytes:
        """Serialized public evaluation keys for the current key set."""
        return self._cpu_client().get_serialized_evaluation_keys()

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

    def transform(self, X: Any) -> np.ndarray:
        """Validate the schema and run the plaintext client preprocessor."""
        self._validate(X)
        return np.asarray(self.preprocessor.transform(X), dtype=np.float64)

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
                "task": self.task,
                "task_name": self.task_name,
                "model_version": self.model_version,
            },
        )
        return request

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

    # -------------------------------------------------------------------- hooks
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
