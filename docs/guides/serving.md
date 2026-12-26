# Serving a compiled model

The serving runtime lets a client run plaintext preprocessing locally and send only
encrypted features to a server that holds `server.zip` — and never sees plaintext features
or the private key.

## Components

| Path | Role | Boundary |
| :--- | :--- | :--- |
| `hesurrogate/runtime/protocol.py` | length-framed wire format (`HEF1`) | no backend import |
| `hesurrogate/runtime/client/` | `HEModelClient`: schema validation → transform → quantise → encrypt → decrypt | **client**; owns the private key |
| `hesurrogate/runtime/server/server.py` | `HEModelServer`, `RuntimePool`, target gate, thread policy | **server**; ciphertexts only |
| `hesurrogate/runtime/server/app.py` | FastAPI host: `GET /api/models`, `GET .../client-specs`, `POST .../predict-fhe`, `/api/policy` | server |
| `hesurrogate/runtime/server/policy.py` | the excluded workflows, as data | — |
| `hesurrogate/control/` | experiment runner, bundle-fidelity helper, process hop | plaintext search |
| `api/` | control plane (`POST/GET /api/experiments`, registry views, policy) | plaintext |
| `hesurrogate_mcp/` | MCP tools: local search/fidelity/compile-status/policy tools | operator machine |

The client-specific cryptographic operations — client/server construction, keygen and
keyset loading, quantised encryption/decryption, evaluation-key deserialization and
bundle artifact export — are routed through
`hesurrogate/backends/concrete_ml.py:ConcreteMLBackend`; `import hesurrogate` stays free of
`concrete`/`torch`. The backend interface and shared `KeyPolicy` are documented in the
{doc}`backends`.

## Wire format

The compiled circuit's input is a **single row** (a `(3, 4)` batch is refused by Concrete's
input validator). `prepare_request` therefore encrypts row by row and frames
`evaluation_keys` plus N payloads with explicit lengths. JSON + base64 was rejected: it
inflates ciphertexts and can carry a plaintext feature matrix under the same content type.

`parse_request` refuses anything that is not exactly one frame (magic, version, count,
lengths, no trailing bytes). The server answers a non-multipart body with **415** and a
pointer to `prepare_request`.

## Client SDK

```python
from hesurrogate.runtime.client import HEModelClient

client = HEModelClient.from_client_specs("build/toy-client-specs.zip", key_dir="keys/")
# client.encrypt_rows(X) / client.predict_batch(X) handle framing + decryption
```

- A `client-specs` download is a **client-only** bundle: `client.zip` +
  `preprocessor.joblib` + the schema-v2 manifest + a README. It omits `server.zip` and
  `quantized_model.joblib`, and `verify_he_bundle(..., allow_missing=...)` verifies every
  file that is present.
- Decryption returns circuit **outputs** (class probabilities for catalogue classifiers; the
  client applies the argmax itself using class labels carried in the bundle metadata).
- The client refuses to place `key_dir` inside the bundle; the private key never leaves the
  client.
- For batch work, `encrypt_rows`, `predict_batch`, `write_hepayloads` and `load_hepayloads`
  produce/read `.hepayloads` ZIP containers (row ciphertexts + `request.json` with schema
  hash, key-set id, row count; strict member allow-list, no plaintext member).

### Client calibration metadata, pre-encryption guardrails and drift hooks

Every bundle records a `schema["calibration_profile"]` inside `preprocessor.joblib`
(client metadata; no new bundle file, so the frozen directory contract is unchanged). It
holds, for both the raw client features and the transformed features entering the circuit:

- per-feature calibration `min` / `max` bounds;
- a quantile sketch (`p05`, `p25`, `p50`, `p75`, `p95`);
- PSI reference decile `psi_edges` and `psi_reference_proportions`;
- `n_rows`, `inputset_fingerprint` and the quantile/PSI bin conventions.

The bounds describe the calibration inputset that shaped the circuit, so inputs outside
them are exactly where silent FHE quantisation overflow becomes possible. The guard is
**opt-in** (`input_guard` defaults to `"off"`):

```python
from hesurrogate.runtime.client import HEModelClient, InputRangeError, PreEncryptionWarning

client = HEModelClient("build/toy.hebundle", key_dir="keys/", input_guard="reject")
report = client.input_range_report(X)       # diagnostic only (no warning, no raise)
try:
    request = client.prepare_request(X)     # raises before any ciphertext is produced
except InputRangeError as error:
    violations = error.report["violations"]
```

| `input_guard` | Out-of-range raw/transformed features | Ciphertext produced? |
| :--- | :--- | :--- |
| `"off"` (default) | no validation | yes |
| `"warn"` | emits `PreEncryptionWarning` (`.report` is the structured report) | yes |
| `"reject"` | raises `InputRangeError` (`.report` is the structured report) | **no** |

Reports are JSON-safe and list each violation per scope (`client` or `transformed`) with
`feature_index`, `feature`, `kind` (`below_min`/`above_max`), calibration bounds, observed
range, `n_rows_out_of_range` and `row_indices`. A bundle without a usable calibration
profile (for example one built before this metadata existed) warns once and skips range
validation even under `"reject"`; `health()["calibration_profile"]` reports availability.

Drift monitoring stays on the client. A lightweight Population Stability Index (PSI)
diagnostic compares a batch against the calibration decile bins:

```python
seen = []
client = HEModelClient("build/toy.hebundle", key_dir="keys/",
                       on_drift=seen.append, drift_threshold=0.25)
report = client.drift_report(X)             # explicit local diagnostic
labels = client.predict_batch(X, send)      # calls on_drift(report) before encryption
```

Per-feature PSI is labelled `stable` (<0.1), `moderate` (<0.25) or `significant`; features
above `drift_threshold` land in `flagged_features`. A broken drift hook is recorded in
`client.drift_hook_failures` and never breaks inference. Features, bounds and drift reports
never cross the server boundary — the server only ever sees ciphertexts, so there is no
server-side live drift monitor by design.

The `hesurrogate-client` CLI exposes the same options on `encrypt` and `predict`:

```bash
hesurrogate-client encrypt --specs specs/ --csv rows.csv --out rows.hepayloads \
    --input-guard reject --drift-threshold 0.25 --drift-log drift.jsonl
```

`--drift-log FILE.jsonl` appends each drift report as one JSON line on the client machine.

### Encrypted local key storage and keygen seed policy

Client keys default to an **envelope-encrypted keystore** (`key_storage="encrypted"`).
Concrete ML's plaintext key-directory layout (`<keyset_id>/secretKey_*`, `pbsKey_*`, ...)
is packed into one AES-256-GCM blob, `keys.enc`, encrypted under a random per-keystore
data-encryption key (DEK). The DEK is wrapped with a key-encryption key (KEK) and the
plaintext `keystore.json` holds only non-secret metadata (key-set id, file digests, KDF
parameters, public evaluation-key digest); seeds and key material never appear there.
The plaintext keyset exists only in an ephemeral `0700` temp directory while Concrete
loads it into memory, and is deleted immediately afterwards.

```python
from hesurrogate.runtime.client import HEModelClient, KeyStorageError

client = HEModelClient("build/toy.hebundle", key_dir="keys/",
                       input_guard="reject", kek_provider=kms_provider)
client.generate_keys()                 # 128-bit OS-entropy seeds by default
print(client.health()["key_storage"])  # mode, environment, kek_source, encrypted_at_rest
```

KEK precedence (first available): `kek_provider=` callable (KMS/keyring adapter) →
`kek=` raw 32-byte key (bytes/base64/hex) → `key_passphrase=` (scrypt, random salt) →
`HESURROGATE_KEY_KEK` (base64/hex) → `HESURROGATE_KEY_KEK_FILE` (0600 file, base64/hex/32
raw bytes). A wrong KEK, tampered blob, tampered metadata or modified ciphertext is
refused (`KeyStorageError`); `evaluation_key_sha256` in metadata additionally verifies the
unlocked keyset matches the public evaluation key captured at keygen time.

| Mode | Detection | Behaviour |
| :--- | :--- | :--- |
| development | default / `HESURROGATE_MODE=dev` | encrypted by default; a local `0600` `.keystore-kek` is generated if no KEK source is given (convenience only) |
| test | `HESURROGATE_MODE=test` or pytest | encrypted default; fixed keygen seeds permitted |
| production | `HESURROGATE_MODE=prod` or `HESURROGATE_ENV=production` | refuses `key_storage="plaintext"`, legacy plaintext key directories, dev-local KEKs and test-seeded keystores; requires an external KEK before keygen/load |

`key_storage="plaintext"` is an explicit development-only opt-out; a development
encrypted client migrates a legacy plaintext keyset into the envelope on first use and
removes the plaintext files. `health()["key_storage"]` reports the mode, environment,
backend, `encrypted_at_rest`, `legacy_plaintext_keys`, `kek_source` and key-set id —
never a KEK or seed.

**Keygen seeds.** `generate_keys()` uses fresh 128-bit OS entropy for both the secret and
encryption seeds (Concrete's bare `FHEModelClient` default is a fixed seed path; the SDK
does not rely on it). Passing `secret_seed=`/`encryption_seed=` is a test-only facility:
outside a test environment it raises `KeygenSeedError`, and a production-mode process
refuses to load a keystore whose seeds are marked as test-fixed. Seeds are stored only
inside the encrypted blob; they are never written to metadata, logs, health output or
error messages.

```bash
# Production keygen: provide the KEK through the environment (or a KMS adapter in code)
export HESURROGATE_MODE=prod
export HESURROGATE_KEY_KEK_FILE=/run/secrets/hesurrogate-kek   # chmod 600
hesurrogate-client keygen --specs specs/
```

`hesurrogate-client keygen --key-storage plaintext` opts into the explicit plaintext
layout in development. In production every CLI subcommand that loads keys needs the same
KEK environment variables.

## Server runtime

```python
from hesurrogate.runtime.server import HEModelServer, RuntimePool

pool = RuntimePool(bundle_dir="var/bundles")     # verifies checksums + target on load
server = HEModelServer(circuit=...)
```

Two gates run before a circuit is served:

1. **Checksums** (`verify_he_bundle`), so a truncated or edited `server.zip` never loads.
2. **Target hardware**: `configuration.fhe.target` (`os`/`arch`/`device`) must equal this
   host; a mismatch is a `409`, not a runtime crash.

Every PBS is CPU-bound and Concrete already runs its own pool. `create_app` sets
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` unless already set, and reports
what it found. Run `workers × threads` no higher than the core count.

### Compilation is main-thread only

Compiling in any thread other than a process's main thread raises:

```text
AttributeError: '_thread._local' object has no attribute 'stack'
```

Concrete Python's tracer keeps `tag_context` in a thread-local initialised at import.
Starlette runs synchronous endpoints in worker threads and MCP tools in anyio worker
threads, so both would hit this. Compile-bearing work therefore runs in a spawned child
process through `hesurrogate.control.worker.run_in_subprocess`.

### Evaluation-key caching

The server keeps an in-memory LRU of deserialized evaluation keys
(`HESURROGATE_EVAL_KEY_CACHE_MB`, default 256 MiB, `0` disables), keyed by SHA-256. Keys are
never logged or written to disk by the cache; metadata-only stats are available.

## Control plane and dashboard

The FastAPI control plane (`api/`, launched with
`uvicorn api.main:create_app --factory --port 8013`) puts a plaintext layer around the
runtime: datasets, EDA, experiment jobs, bundle registry, gates, keys and inference. See
{doc}`../api-design` and {doc}`../deployment` for routes and operation.

`POST /api/experiments` fits, compiles and scores candidates with `fhe="simulate"` inside
one request, bounded by request limits (rows 10–2000, `n_bits` 2–8, `max_iter` ≤ 20,
`cv` 2–5). Leaderboard rows label every number with its mode: `accuracy_simulated`,
`accuracy_float` and `float_vs_simulated` are three different claims.

The legacy single-file dashboard is kept at `webui/legacy/index.html` as a no-build
fallback; the React SPA (`webui/`) is the current interface ({doc}`../webui-design`).

## Workflows that are refused by design

`EXCLUDED_SERVER_WORKFLOWS` (returned by `GET /api/policy`) names the workflows that cannot
run on the server, each with its reason and where it lives instead:

- live drift monitoring on encrypted traffic → client-side SDK hooks;
- row-level explain → client-side diagnostics ({doc}`explainability`);
- encrypted general retraining → the plaintext optimisation plane;
- heterogeneous stacking ensembles → a single compiled circuit;
- recursive encrypted forecasting → repeated client requests.

## Reference measurements

Development host, 80 rows × 4 features, logistic regression (`n_bits=4`):

| Quantity | Value |
| :--- | ---: |
| compile (fit → circuit) | 0.052 s |
| bundle register (save + verify) | 0.022 s |
| `client.zip` / `server.zip` | 2.7 KB / 2.4 KB |
| client keygen | 0.003 s (no PBS) |
| serialized evaluation keys | 64 B |
| ciphertext per row (request) | 360 B |
| server run | 1.9 ms/row |
| decrypt + dequantise | 0.8 ms/row |
| response ciphertext per row | 7.8 KB |
| agreement with `fhe="simulate"` | 1.0000 |

The response is ~22× the request ciphertext: the output carries the full class RLWE
payload. Budget by row count, not by input width.

A PBS-bearing circuit (depth-3 tree, `n_bits=2`) has 9 programmable bootstraps and
secret / keyswitch / bootstrap key sizes of 40 KB / 62.5 MB / 248 MB. Keygen is where the
wall clock goes; do not generalise the linear numbers to trees.

## Limitations

- No encrypted latency claim from the linear number above: tree and network circuits pay
  bootstrapping per comparison/activation. Measure before promising a latency budget.
- Keygen for PBS circuits takes seconds to tens of seconds and is not budgeted here.
- Authentication and TLS are not built into the FHE runtime: it sits behind a gateway or
  proxy. The control plane is single-tenant unless you enable authentication
  (`HESURROGATE_REQUIRE_AUTH=1`).
- Key custody stays on the client; only public evaluation keys reach the server.
- Calibration-range guardrails are heuristic: bounds come from the calibration inputset and
  do not prove that an in-range row cannot overflow a particular quantisation grid; PSI on
  small batches is noisy. Treat them as pre-encryption warnings, not a formal guarantee.
- Encrypted key storage protects keys at rest with the configured KEK; it does not defend
  a compromised host, process memory, or a stolen KEK/passphrase. The development-local
  `.keystore-kek` file is colocated and is refused in production. Plaintext key files exist
  briefly in a `0700` temp directory while Concrete loads them into memory; they are
  removed immediately after loading (no key material is written into the bundle).
- Keygen seeds persist inside the encrypted blob by necessity (Concrete derives its cache
  path from them); protecting the keystore therefore also protects the private key. There
  is no built-in KMS/OS-keyring client: supply a `kek_provider` callable or environment
  key from your secret manager.
- No request queue or rate limiting in the runtime; backpressure belongs to the proxy/worker
  configuration.
- Per-row framing is simple, not optimal: circuit-level batching would require circuits
  compiled for a fixed batch shape, which concrete-ml 1.9 does not expose for these
  estimators.
- Hybrid multi-segment models have their own runtime and bundle format; see
  {doc}`hybrid-models`.
