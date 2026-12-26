"""Backend-agnostic key policy abstraction.

``KeyPolicy`` pools the limits the serving runtime already enforced for hybrid keys
(``ttl_seconds``, ``max_key_bytes``, ``max_total_bytes``, ``max_keys``,
``max_input_bytes``) with backend-selection and multi-party requirements
(``backend``, ``ciphertext_format``, ``require_threshold``, ``max_participants``,
``min_threshold``, ``allow_plaintext_key_storage``). One policy object can therefore
gate both single-key Concrete ML serving and a future threshold OpenFHE backend.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

__all__ = ["KeyPolicy", "KeyPolicyError"]

#: A PBS-bearing segment's bootstrap keys measured ~248 MB on this stack (Phase 6).
DEFAULT_MAX_KEY_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 4 * 1024**3
DEFAULT_MAX_KEYS = 1024
DEFAULT_TTL_SECONDS = 3600.0
DEFAULT_MAX_INPUT_BYTES = 16 * 1024 * 1024


class KeyPolicyError(ValueError):
    """A key policy is internally inconsistent or incompatible with a backend."""


@dataclass
class KeyPolicy:
    """Backend-agnostic policy for key lifecycle, limits and multi-party setup.

    Attributes:
        backend: Required backend identifier (default ``"concrete-ml"``).
        ciphertext_format: Required ciphertext format, or ``None`` for the backend
            default.
        allow_plaintext_key_storage: Whether explicit unencrypted client key storage is
            permitted by policy (production mode still refuses it in the client keystore).
        require_threshold: Require a threshold scheme (incompatible with single-key
            backends such as Concrete ML).
        min_threshold: Minimum acceptable decryption threshold when thresholding is used.
        max_participants: Largest number of key-owning parties accepted.
        ttl_seconds: Age after which an uploaded evaluation key is swept.
        max_key_bytes: Largest single uploaded key accepted.
        max_total_bytes: Largest total key footprint held at any time.
        max_keys: Largest number of live keys.
        max_input_bytes: Largest ciphertext body accepted by evaluation endpoints.
    """

    backend: str = "concrete-ml"
    ciphertext_format: str | None = None
    allow_plaintext_key_storage: bool = False
    require_threshold: bool = False
    min_threshold: int = 1
    max_participants: int = 32
    ttl_seconds: float = DEFAULT_TTL_SECONDS
    max_key_bytes: int = DEFAULT_MAX_KEY_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    max_keys: int = DEFAULT_MAX_KEYS
    max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES

    def validate_values(self) -> None:
        """Check that numeric limits are sane and mutually consistent."""
        if not isinstance(self.backend, str) or not self.backend:
            raise KeyPolicyError("policy.backend must be a non-empty string")
        if self.min_threshold < 1:
            raise KeyPolicyError("policy.min_threshold must be >= 1")
        if self.max_participants < 1:
            raise KeyPolicyError("policy.max_participants must be >= 1")
        if self.min_threshold > self.max_participants:
            raise KeyPolicyError(
                "policy.min_threshold cannot exceed policy.max_participants"
            )
        for name in (
            "ttl_seconds",
            "max_key_bytes",
            "max_total_bytes",
            "max_keys",
            "max_input_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise KeyPolicyError(f"policy.{name} must be a non-negative number")

    def validate_backend(self, backend: Any) -> None:
        """Validate this policy against a :class:`CryptoBackend` instance."""
        self.validate_values()
        capabilities = backend.capabilities()
        if self.backend != capabilities.name:
            raise KeyPolicyError(
                f"policy selects backend {self.backend!r}, but this backend is "
                f"{capabilities.name!r}"
            )
        if (
            self.ciphertext_format is not None
            and self.ciphertext_format not in capabilities.ciphertext_formats
        ):
            raise KeyPolicyError(
                f"policy requires ciphertext_format {self.ciphertext_format!r}; "
                f"{capabilities.name} supports {list(capabilities.ciphertext_formats)}"
            )
        if self.require_threshold and not capabilities.supports_threshold:
            raise KeyPolicyError(
                f"policy.require_threshold is set, but the {capabilities.name} backend is "
                "single-key and does not support threshold keys"
            )

    def check_key_request(self, request: Any, capabilities: Any) -> None:
        """Validate a :class:`KeyRequest` against this policy and capabilities."""
        self.validate_values()
        participants = request.participants
        if isinstance(participants, bool) or not isinstance(participants, int):
            raise KeyPolicyError("request.participants must be an integer")
        if participants < 1:
            raise KeyPolicyError("request.participants must be >= 1")
        if participants > self.max_participants:
            raise KeyPolicyError(
                f"request asks for {participants} participants, above policy "
                f"max_participants={self.max_participants}"
            )
        threshold = request.threshold
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, int):
                raise KeyPolicyError("request.threshold must be an integer or None")
            if threshold < 1 or threshold > participants:
                raise KeyPolicyError(
                    f"request.threshold={threshold} must be in [1, participants={participants}]"
                )
            if not capabilities.supports_threshold:
                from hesurrogate.backends.base import BackendNotSupportedError

                raise BackendNotSupportedError(
                    f"{capabilities.name} backend is single-key and has no threshold mode"
                )
        if self.require_threshold:
            if threshold is None or threshold < self.min_threshold:
                raise KeyPolicyError(
                    "policy.require_threshold requires request.threshold >= "
                    f"min_threshold={self.min_threshold}"
                )
        if participants > 1 and not capabilities.supports_threshold:
            from hesurrogate.backends.base import BackendNotSupportedError

            raise BackendNotSupportedError(
                f"{capabilities.name} backend supports a single key owner only; "
                f"participants={participants} needs a threshold backend"
            )
        options = getattr(request, "options", {}) or {}
        key_storage = options.get("key_storage")
        if key_storage == "plaintext" and not self.allow_plaintext_key_storage:
            raise KeyPolicyError(
                "policy forbids plaintext key storage; use key_storage='encrypted'"
            )
        if key_storage not in (None, "encrypted", "plaintext"):
            raise KeyPolicyError(
                f"request.options.key_storage must be 'encrypted' or 'plaintext'; got "
                f"{key_storage!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe policy snapshot."""
        return {item.name: getattr(self, item.name) for item in fields(self)}
