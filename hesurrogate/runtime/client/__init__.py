"""Client Cryptographic SDK (Phase 6.1).

Owns the private key, the plaintext ``client_preprocessor`` and de-quantisation /
post-processing. Wraps Concrete ML's ``FHEModelClient`` lazily: importing this package
pulls neither ``concrete`` nor ``torch``.

Boundary: everything here runs **client-side**. Features are validated against the
bundle schema, transformed, quantised and encrypted here; only serialized ciphertexts
and evaluation keys cross to the server.
"""

from hesurrogate.runtime.client.client import (
    ClientError,
    EncryptedRequest,
    FeatureSchemaError,
    HEModelClient,
    Transport,
)

__all__ = [
    "ClientError",
    "EncryptedRequest",
    "FeatureSchemaError",
    "HEModelClient",
    "Transport",
]
