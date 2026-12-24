# Hybrid multi-segment models

A **hybrid** model is the exception to the one-terminal-estimator rule: the client holds the
model and its non-remote weights, while selected named submodules run as separate FHE
circuits on a server. Features and the private key still never leave the client.

Hybrid models are a distinct structure (`structure="hybrid"`), not a flag on
`SplitFHEPipeline`. Bundles are `.hybridbundle` directories and are refused by
`SplitFHEPipeline` consumers.

## Public API

| Path | Role |
| :--- | :--- |
| `hesurrogate/adapters/hybrid.py` | `HybridSplitPipeline`: module-name validation, `compile`, `predict_float`, `predict_simulate`, `predict_proba`, per-module `circuit_profiles`, `fhe_summary` |
| `hesurrogate/bundle/hybrid_bundle.py` | `HybridHEBundle.save`, `verify_hybrid_bundle`, `load_hybrid_client_model`, leak guard for `complete_model.pth` |
| `hesurrogate/runtime/client/hybrid.py` | `HybridClient`: loads the bundle, owns the private key, points at a runtime |
| `hesurrogate/compiler/hybrid_stage.py` | `HybridCompilerStage`: calibration warnings, compile, float-vs-simulated gate |
| `hesurrogate/runtime/server/hybrid.py` | server routes implementing Concrete's hybrid contract, with key policy |

You name which `named_modules()` entries run remotely. Automatic module selection and
hybrid search are not supported.

## Bundle layout

```
mlp.hybridbundle/
  client_model.pth                   # non-remote weights
  linear1/po_1_4_pc/{client,server}.zip
  linear2/po_1_8_pc/{client,server}.zip
  mlp.hybridbundle.manifest.json     # SHA-256 per artifact, target, per-module profiles
```

`save_and_clear_private_info` writes a `complete_model.pth` containing the **full** model,
server segments included. It is deleted at save time, its hash is recorded as omitted, and
both save and verify refuse a bundle that contains it.

## Important behaviours

- **The client bundle has no remote weights.** Concrete saves the state dict after
  substituting a `RemoteModule` placeholder, so the remote segments' parameters are absent
  from `client_model.pth`. A bundle-loaded client cannot run a full forward on its own — not
  even `fhe="disable"`, because the placeholder's parameters are freshly initialised, not
  trained.
- **`init_client` is server-driven.** It calls `/list_shapes` and `/get_client` to fetch
  each segment's `client.zip` and `/add_key` to upload evaluation keys. Simulation from a
  saved bundle is impossible without a runtime; only the compiling process can simulate.
- **The client's only mode is `fhe="remote"`.** `HybridFHEModel.forward` defaults to
  `fhe="disable"` and resets every module's mode, so you must pass `fhe="remote"` on every
  call. `disable`/`simulate` fail because the remote weights and quantised modules are
  server-side.
- **Quantised segments can change decisions.** With one segment float and simulated labels
  agreed on 5/5 rows; with two segments they agreed on 4/5 (0.8). The stage reports it and
  fails by default (tolerance 0).

## Compilation gate

```python
from hesurrogate.compiler.hybrid_stage import HybridCompilerStage

stage = HybridCompilerStage()
result = stage.run(hybrid_pipeline, X_cal, X_verify)
result.passed            # float-vs-simulated gate result
```

Calibration warnings and float-vs-simulated agreement are reported per segment. The gate
currently compares only the verification rows in the compiling process.

## Runtime

`hesurrogate/runtime/server/hybrid.py` implements Concrete's hybrid contract at the app
root:

| Route | Fields | Response |
| :--- | :--- | :--- |
| `GET /list_shapes` | `model_name`, `module_name` (urlencoded body or query) | JSON shape keys |
| `GET /get_client` | + `input_shape` | `client.zip` bytes |
| `POST /add_key` | multipart `key` + the three fields | `{"uid"}` |
| `POST /compute` | multipart `model_input` + `uid` + fields | ciphertext bytes |

Concrete's client sends GET fields in a urlencoded **body**, not a query string; the routes
accept both. Typed refusals: unknown module/shape `404`, unknown or expired uid `410`,
oversize payload `413`.

The runtime wraps `HybridFHEModelServer` with a `KeyPolicy` (per-instance key directory,
`max_key_bytes` 512 MB default, `max_total_bytes` 4 GB, `max_keys` 1024, `ttl_seconds` 3600
swept on every request, `max_input_bytes` 16 MB). The ciphertext path never parses features:
a non-ciphertext body fails inside Concrete's deserializer and is reported as a typed
error.

## Reference measurements

Development host, `MLP(4→8→2)`, 40×4 rows, seed 0:

| Quantity | One segment (`linear1`) | Two segments (`linear1`, `linear2`) |
| :--- | ---: | ---: |
| compile | 0.6015 s | 0.1242 s |
| verify (5 rows) | 0.089 s | 0.114 s |
| float-vs-simulated agreement | 1.0 (5/5) | 0.8 (4/5) |
| gate passed | yes | no (tolerance 0) |
| `client_model.pth` | 1,548 B | 984 B |
| bundle, all files | 10,189 B | 15,328 B |

Per-module circuit counters (two-segment case): `linear1` 8-bit, 0 PBS, complexity 733;
`linear2` 7-bit, 0 PBS, complexity 704. Compile timings are dominated by process warm-up;
do not read the two timings as a scaling law.

Serving one linear segment over HTTP (`benchmarks/p6b_hybrid_serving.json`): `init_client`
15.6 ms; evaluation keys on disk 5,944 B; ciphertext per row 360 B; encrypt 2.4 ms/row;
server compute (warm) 3.0 ms/row; decrypt 0.8 ms/row; end-to-end 10 rows 100 ms; response
ciphertext 47,240 B per row; encrypted argmax identical to simulated.

## Security posture

- `/add_key` accepts caller-supplied bytes. The caps and TTL bound the damage; they do not
  authenticate anyone. Deploy behind a gateway or shared-token proxy and never expose the
  runtime directly to the internet.
- Keys uploaded are public FHE parameters, not secrets; the private key never reaches the
  server.
- The manifest records target `os`/`arch`/`device`; the hybrid runtime does not yet enforce
  it (the standard split runtime does). Recompile on the target architecture instead of
  serving across architectures.

## Limitations

- No automatic module selection, no hybrid search, no hybrid registry promotion
  (`HEModelRegistry` gates one `server.zip`).
- The gate compares only the verification rows and only in the compiling process.
- Encrypted equality has been checked on a small socket test with two keygens over a real
  socket; that is evidence for that circuit, not a universal equality guarantee.
- No PBS-bearing segment has been benchmarked: keygen and memory for a PBS segment
  (~248 MB bootstrap keys) are not measured.
- The manifest's calibration block is empty (`n_rows: None`): the bundle records profiles,
  not the calibration matrix (the inputset is plaintext client data).
- Per-module `n_bits` is passed through to Concrete as a dict but is not covered by tests.
