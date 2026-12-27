"""Backend registry and backend-agnostic crypto abstractions."""

from __future__ import annotations

import os
from typing import Any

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
from hesurrogate.backends.concrete_ml import (
    KEY_MATERIAL_SCHEMA,
    CompileError,
    ConcreteMLBackend,
    KeyRequestError,
)
from hesurrogate.backends.openfhe import OpenFHEBackend, OpenFHEDGKSession
from hesurrogate.backends.policy import KeyPolicy, KeyPolicyError

__all__ = [
    "BACKEND_ENV",
    "KEY_MATERIAL_SCHEMA",
    "BackendCapabilities",
    "BackendError",
    "BackendNotSupportedError",
    "CiphertextBatch",
    "CompileError",
    "CompileRequest",
    "CompiledCircuit",
    "ConcreteMLBackend",
    "CryptoBackend",
    "KeyMaterial",
    "KeyMaterialError",
    "KeyPolicy",
    "KeyPolicyError",
    "KeyRequest",
    "KeyRequestError",
    "OpenFHEBackend",
    "OpenFHEDGKSession",
    "available_backends",
    "get_backend",
    "register_backend",
]

#: Environment variable selecting the default backend when ``get_backend(None)`` is used.
BACKEND_ENV = "HESURROGATE_CRYPTO_BACKEND"
_DEFAULT_BACKEND = "concrete-ml"
_REGISTRY: dict[str, type[CryptoBackend]] = {
    ConcreteMLBackend.name: ConcreteMLBackend,
    OpenFHEBackend.name: OpenFHEBackend,
}


def register_backend(name: str, backend_cls: type[CryptoBackend]) -> None:
    """Register a :class:`CryptoBackend` implementation under ``name``."""
    if not name or not isinstance(name, str):
        raise BackendError("backend name must be a non-empty string")
    if not issubclass(backend_cls, CryptoBackend):
        raise BackendError(f"{backend_cls!r} is not a CryptoBackend subclass")
    _REGISTRY[name] = backend_cls


def get_backend(name: str | None = None, **kwargs: Any) -> CryptoBackend:
    """Instantiate a registered backend (default from ``HESURROGATE_CRYPTO_BACKEND``).

    Args:
        name: Registered backend name; ``None`` reads ``HESURROGATE_CRYPTO_BACKEND``
            (falling back to ``"concrete-ml"``).
        **kwargs: Forwarded to the backend constructor (for example ``policy=`` or
            client keystore ``kek=`` for :class:`ConcreteMLBackend`).

    Raises:
        BackendNotSupportedError: Unknown backend name or backend not importable.
    """
    selected = name or (os.environ.get(BACKEND_ENV) or "").strip() or _DEFAULT_BACKEND
    backend_cls = _REGISTRY.get(selected)
    if backend_cls is None:
        raise BackendNotSupportedError(
            f"unknown crypto backend {selected!r}; registered: {sorted(_REGISTRY)}"
        )
    if not backend_cls.is_available():
        extra = getattr(backend_cls, "optional_extra", None)
        hint = (
            f"; install the optional extra with `pip install 'hesurrogate[{extra}]'`"
            if extra
            else ""
        )
        raise BackendNotSupportedError(
            f"crypto backend {selected!r} is registered but its dependency is not installed"
            f"{hint}"
        )
    return backend_cls(**kwargs)


def available_backends() -> dict[str, bool]:
    """Map every registered backend name to whether its dependency is importable."""
    return {
        name: bool(backend_cls.is_available()) for name, backend_cls in sorted(_REGISTRY.items())
    }
