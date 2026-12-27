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

| Capability | `concrete-ml` | `openfhe` |
| :--- | :--- | :--- |
| ciphertext format | `concrete` | `CKKS`, `BFV` |
| simulation | yes (plaintext replay, not encryption) | no |
| threshold keys / DKG | no | yes (full-threshold, DKG) |
| homomorphic add / scale | no | yes |
| re-encryption | no | no |
| encrypted aggregation | no | yes |

## OpenFHEBackend (threshold CKKS/BFV)

`OpenFHEBackend` implements distributed key generation (DKG), a shared global public
key/context export, homomorphic addition and plaintext-scalar multiplication, and
threshold collective decryption using OpenFHE's Python bindings. Install the optional
extra:

```bash
pip install 'hesurrogate[openfhe]'
# Python 3.11 on linux x86_64 resolves openfhe==1.6.2.0.22.4 (manylinux_2_34 wheel)
```

`OpenFHEBackend` imports `openfhe` lazily; importing `hesurrogate` or
`hesurrogate.backends` never loads the native extension. If the wheel is absent,
`get_backend("openfhe")` and backend methods raise an error naming the `openfhe` extra.

```python
import numpy as np
from hesurrogate.backends import KeyRequest, OpenFHEBackend

backend = OpenFHEBackend(scheme="CKKS", batch_size=8, multiplicative_depth=2)
parties = backend.dkg_session(KeyRequest(participants=3, threshold=3))

vectors = [np.array([1.0, 2.0, 3.0]),
           np.array([10.0, 20.0, 30.0]),
           np.array([100.0, 200.0, 300.0])]
weights = [0.2, 0.3, 0.5]

# Each party encrypts locally under the shared public key.
batches = [backend.encrypt(party, vector)
           for party, vector in zip(parties, vectors, strict=True)]
# The aggregator computes the encrypted weighted sum.
scaled = [backend.homomorphic_scale(batch, w)
          for batch, w in zip(batches, weights, strict=True)]
aggregate = backend.homomorphic_add(scaled)
# All parties produce a partial decryption; fusion recovers the plaintext sum.
shares = [backend.threshold_decrypt_share(party, aggregate) for party in parties]
result = backend.combine_decryption_shares(shares)
```

What each operation means:

* **DKG** — party 0 runs OpenFHE `KeyGen`; each later party runs
  `MultipartyKeyGen(previous_public_key)`. The final joined public key is shared by all
  parties (the same `public_key` bytes and `key_id`); every party keeps its own secret
  share. `generate_key_material(KeyRequest(participants=n, threshold=n))` returns the
  lead material convenience handle; `dkg_party_materials(lead)` returns all party
  materials.
* **Public key export** — `export_public_context(keys)` returns the self-contained JSON
  envelope holding the serialized `CryptoContext` and joined `PublicKey`; it contains no
  secret share. `serialize_key_material(keys)` carries that envelope plus non-secret
  metadata; `include_secret=True` additionally serializes a party's secret share and is
  the caller's responsibility (`deserialize_key_material` restores it).
* **Homomorphic aggregation** — `homomorphic_add(batches)` sums matching ciphertext
  batches (`EvalAdd`, depth 0) and `homomorphic_scale(batch, scalar)` multiplies by a
  plaintext scalar (`EvalMult(ct, pt)`). CKKS accepts real scalars; BFV requires integer
  plaintexts and integer scalars and returns exact integer results. Batches carry the
  public context (`public_key`) and metadata (scheme, key id, vector width, row count).
* **Collective decryption** — party 0 is the OpenFHE decryption lead
  (`MultipartyDecryptLead`), other parties use `MultipartyDecryptMain`, and
  `combine_decryption_shares` fuses the shares with `MultipartyDecryptFusion`. Shares
  are self-contained JSON envelopes without secret key bytes.

`KeyPolicy(backend="openfhe", ciphertext_format="CKKS")` (or `"BFV"`) validates against
the backend. `ciphertext_format` must match the instance scheme. For example:

```python
from hesurrogate.backends import KeyPolicy

policy = KeyPolicy(backend="openfhe", ciphertext_format="CKKS",
                   require_threshold=True, min_threshold=2, max_participants=8)
OpenFHEBackend(scheme="CKKS", policy=policy)
```

### Measured on the development host

Medians over five repeated calls; DKG was a single 3-party run, CKKS with batch size 8
and multiplicative depth 2:

| Operation | CKKS | BFV |
| :--- | :---: | :---: |
| 3-party DKG key generation | 0.032 s | 0.021 s |
| `encrypt` (3-value vector) | 0.0085 s | 0.0183 s |
| `homomorphic_scale` | 0.0060 s | 0.0142 s |
| `homomorphic_add` (3 batches) | 0.0119 s | 0.0287 s |
| `threshold_decrypt_share` | 0.0259 s | 0.0228 s |
| `combine_decryption_shares` (3 shares) | 0.0111 s | 0.0282 s |
| public context envelope | 1,050,980 B | 1,750,498 B |
| aggregated ciphertext | 787,679 B | 1,312,321 B |
| one secret share | 394,036 B | 656,356 B |

These are real encrypted executions (`OpenFHE`), not simulation; timings are host- and
parameter-dependent and are not used as test assertions.

## Registry

```python
from hesurrogate.backends import available_backends, get_backend

available_backends()        # {"concrete-ml": True, "openfhe": True} (when installed)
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
* `OpenFHEBackend` implements **full-threshold** collective decryption: every party
  share is required, so `threshold` must equal `participants` (t-of-n quorum decryption is
  not exposed by OpenFHE's Python bindings). Model circuit compilation/evaluation and
  re-encryption are not implemented on this backend in this release; it provides
  encrypted vector aggregation primitives. `BFV` is exact-integer only (fractional
  weights need `CKKS`).
* The `openfhe` wheel currently installs on CPython 3.11+ linux x86_64
  (manylinux_2_34); other platforms can still use the library and the Concrete ML backend
  without the extra.
* Public key material serialization carries no private key bytes; moving a client to
  another machine also requires the encrypted keystore (`key_dir`) and its KEK. For
  OpenFHE, `include_secret=True` is an explicit opt-in that does serialize a party's
  secret share.
* A compiled circuit bundle is architecture-bound (`linux/amd64` on this stack); the
  backend does not relax the bundle's target check.
