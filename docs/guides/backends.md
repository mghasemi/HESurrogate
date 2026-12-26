# Cryptographic backends and key policy

HESurrogate isolates the FHE library behind a small, backend-agnostic interface. The
Concrete ML integration used by the serving runtime and bundle writer is now a
`CryptoBackend` implementation (`ConcreteMLBackend`), and serving key limits live in one
`KeyPolicy` object shared by single-key and multi-party configurations.

Nothing in `hesurrogate.backends` imports `concrete` or `torch` at module import time:
the optional FHE dependency is loaded only when a backend method that needs it runs.

## `CryptoBackend`

A backend covers five operations:

| Operation | Methods |
| :--- | :--- |
| Key generation / serialization | `generate_key_material`, `serialize_key_material`, `deserialize_key_material`, `export_public_context` |
| Circuit compilation / loading | `compile_circuit`, `save_circuit`, `load_circuit` |
| Encrypted evaluation | `encrypt`, `evaluate` |
| Decryption | `decrypt` |
| Optional multi-party / homomorphic ops | `reencrypt`, `homomorphic_add`, `homomorphic_scale`, `threshold_decrypt_share`, `combine_decryption_shares` |

A backend declares what it supports through `BackendCapabilities`; an unsupported
optional operation raises `BackendNotSupportedError` instead of failing with an obscure
library error.

```python
from hesurrogate.backends import ConcreteMLBackend, CompileRequest
from hesurrogate.bundle import load_he_bundle

backend = ConcreteMLBackend()
loaded = backend.load_circuit("build/toy.hebundle")
print(loaded.metadata["ciphertext_format"], loaded.bundle_dir)
```

## `ConcreteMLBackend`

`ConcreteMLBackend` wraps Concrete ML's single-key TFHE deployment: `FHEModelClient`,
`FHEModelServer`, keyset generation/loading, quantised encryption/decryption and
`FHEModelDev` export. The serving client and server modules call this backend for those
primitives, so Concrete-specific imports live in one adapter.

```python
from hesurrogate.backends import (
    CompileRequest, ConcreteMLBackend, KeyRequest,
)

backend = ConcreteMLBackend()  # default encrypted key storage
circuit = backend.compile_circuit(
    CompileRequest(model=compiled_pipeline, X_calibration=X, options={"task_name": "toy"})
)
keys = backend.generate_key_material(
    KeyRequest(context={"circuit": circuit, "key_dir": "client-keys"})
)
batch = backend.encrypt(keys, X[:2])
response = backend.evaluate(circuit, batch)
values = backend.decrypt(keys, response)
```

Every call above is explicit about the side of the FHE boundary:

* `compile_circuit`, key generation and `encrypt`/`decrypt` run on the **client / development**
  side (plaintext model inputs and private key material stay there).
* `evaluate` runs on the **server** side and receives only serialized ciphertexts plus
  serialized public evaluation keys.
* `compile_circuit` writes a temporary `.hebundle` that `CompiledCircuit.close()` removes;
  pass `options={"bundle_dir": path}` to write the bundle permanently, or use
  `save_circuit(circuit, path)` to copy it later.

`serialize_key_material` writes a public JSON descriptor (backend, key id, public key
bytes, non-secret metadata). `include_secret=True` is refused for `ConcreteMLBackend`:
the private key stays in the client keystore configured by `HEModelClient`, documented in
the [serving guide](serving). A fresh process can reconstruct a usable client
from the public descriptor and the encrypted keystore when it has the same KEK and
`key_dir`.

Concrete ML's capabilities are deliberately narrow:

| Capability | `concrete-ml` |
| :--- | :--- |
| ciphertext format | `concrete` |
| simulation | yes (plaintext replay, not encryption) |
| threshold keys / DKG | no |
| homomorphic add / scale | no |
| re-encryption | no |
| encrypted aggregation | no |

## Registry

```python
from hesurrogate.backends import available_backends, get_backend

available_backends()        # {"concrete-ml": True}
backend = get_backend()     # HESURROGATE_CRYPTO_BACKEND or "concrete-ml"
```

`get_backend(None)` reads `HESURROGATE_CRYPTO_BACKEND`; an unknown or uninstalled
backend raises `BackendNotSupportedError`. New backends register with
`register_backend(name, cls)`.

## `KeyPolicy`

`KeyPolicy` (also re-exported from `hesurrogate.runtime.server.hybrid` for existing
hybrid-key callers) combines backend selection, multi-party requirements and the
serving limits:

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `backend` | `"concrete-ml"` | Backend the policy is valid for |
| `ciphertext_format` | `None` | Required ciphertext format (backend default when `None`) |
| `allow_plaintext_key_storage` | `False` | Whether explicit plaintext client key storage is permitted by policy |
| `require_threshold` | `False` | Require a threshold scheme |
| `min_threshold` | `1` | Minimum accepted decryption threshold |
| `max_participants` | `32` | Largest number of key-owning parties |
| `ttl_seconds` | `3600.0` | Evaluation-key upload TTL |
| `max_key_bytes` | `512 MiB` | Largest single uploaded key |
| `max_total_bytes` | `4 GiB` | Largest total live key footprint |
| `max_keys` | `1024` | Largest number of live keys |
| `max_input_bytes` | `16 MiB` | Largest ciphertext request body |

```python
from hesurrogate.backends import ConcreteMLBackend, KeyPolicy

backend = ConcreteMLBackend(policy=KeyPolicy(ciphertext_format="concrete"))
backend.validate_policy(KeyPolicy(ttl_seconds=600, max_key_bytes=64 * 1024 * 1024))
```

`validate_backend` and `check_key_request` fail early with `KeyPolicyError` (or
`BackendNotSupportedError` when the backend is single-key and a multi-party request is
made). In production mode the client keystore independently refuses plaintext key
storage regardless of this policy flag.

## Limitations

* `ConcreteMLBackend` is single-key TFHE: no distributed key generation, threshold
  decryption, ciphertext addition/scaling or re-encryption. Those methods exist on the
  interface and raise `BackendNotSupportedError`.
* Public key material serialization carries no private key bytes; moving a client to
  another machine also requires the encrypted keystore (`key_dir`) and its KEK.
* A compiled circuit bundle is architecture-bound (`linux/amd64` on this stack); the
  backend does not relax the bundle's target check.
