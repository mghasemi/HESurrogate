# P6.2b.1 — Hybrid bundles, client loading, and the simulate gate

*The first half of the deferred hybrid work: a hybrid pipeline, a verifiable
`.hybridbundle`, and a validate/compile/compare gate. The HTTP runtime and key lifecycle
are P6.2b.2.*

---

## 1. Why this is a separate structure

Every other HESurrogate layer assumes **one terminal estimator**: the search space picks
it, the compiler stage compiles it, the bundle stores its two zips, the fidelity report
profiles its one circuit. A hybrid model inverts that: the client holds the model, and only
named submodules travel to the server, each compiled into its own per-shape circuit.

So this lands as a second, explicitly-named structure (`structure="hybrid"`), not as a flag
on `SplitFHEPipeline`. The invariant it adds, recorded in `AGENTS.md`:

> **Hybrid exception.** For hybrid pipelines the client holds the model and its non-remote
> weights; the server holds the designated segments' weights and circuits. The private key
> and plaintext features still never leave the client.

---

## 2. What landed

| Path | Role |
| :--- | :--- |
| `hesurrogate/adapters/hybrid.py` | `HybridSplitPipeline`: module-name validation, `compile`, `predict_float`, `predict_simulate`, `predict_proba`, per-module `circuit_profiles`, `fhe_summary` |
| `hesurrogate/bundle/hybrid_bundle.py` | `HybridHEBundle.save`, `verify_hybrid_bundle`, `load_hybrid_client_model`, leak guard for `complete_model.pth` |
| `hesurrogate/runtime/client/hybrid.py` | `HybridClient`: loads the bundle, owns the private key, points at a runtime |
| `hesurrogate/compiler/hybrid_stage.py` | `HybridCompilerStage`: calibration warnings, compile, float-vs-simulated gate |
| `tests/hybrid/` | 23 tests (adapter, bundle, client, stage) |

Bundle layout:

```
mlp.hybridbundle/
  client_model.pth                   # non-remote weights (798–1548 B in the measurements)
  linear1/po_1_4_pc/{client,server}.zip
  linear2/po_1_8_pc/{client,server}.zip
  mlp.hybridbundle.manifest.json     # SHA-256 per artifact, target, per-module profiles
```

---

## 3. Four measured facts that changed the design

1. **`save_and_clear_private_info` writes `complete_model.pth`** — the full model, server
   segments included. It is deleted at save time, its hash is recorded as omitted, and both
   `save` and `verify` refuse a bundle that contains it. A test plants the file to prove the
   refusal.
2. **The client model has no remote weights.** Concrete saves the state dict *after*
   substituting a `RemoteModule` placeholder, so `linear1.private_module.*` is absent from
   `client_model.pth`. Loading therefore only matches inside `HybridFHEModel`, and a
   bundle-loaded client **cannot** run a full forward on its own — not even
   `fhe="disable"`, because the placeholder's parameters are freshly initialised, not
   trained. The first plan revision (an offline float path) was wrong; the loader now
   reports exactly which keys may be missing and the client raises `HybridClientError`
   with a pointer to P6.2b.2.
3. **`init_client` is server-driven.** It calls `/list_shapes` and `/get_client` to fetch
   each segment's `client.zip` and `/add_key` to upload evaluation keys. Simulation from a
   saved bundle is impossible without a runtime; only the compiling process can simulate.
4. **Two quantised segments can change decisions.** With `linear1` only (`n_bits=4`), float
   and simulated labels agreed on 5/5 rows; with `linear1` *and* `linear2`, they agreed on
   4/5 (`0.8`). The gate reports it and fails by default — the number is the point, not a
   nuisance.

---

## 4. Measured

Source: `benchmarks/p6b_hybrid.py` → `benchmarks/p6b_hybrid.json`. Host: CPython 3.11.15,
torch 2.3.1+cpu, concrete-ml 1.9.0, `MLP(4→8→2)`, 40×4 rows, seed 0.

| Quantity | One segment (`linear1`) | Two segments (`linear1`, `linear2`) |
| :--- | ---: | ---: |
| compile | 0.6015 s | 0.1242 s |
| verify (5 rows) | 0.089 s | 0.114 s |
| float-vs-simulated agreement | 1.0 (5/5) | **0.8 (4/5)** |
| gate passed | yes | **no** (tolerance 0) |
| `client_model.pth` | 1,548 B | 984 B |
| bundle, all files | 10,189 B | 15,328 B |
| bundle save | 0.018 s | 0.018 s |
| bundle verify | 0.0002 s | 0.0002 s |

Per-module circuit counters (two-segment case): `linear1` 8-bit circuit, 0 PBS, complexity
733; `linear2` 7-bit, 0 PBS, complexity 704.

The compile timings are dominated by process warm-up, not by segment count; do not read
`0.60 s` vs `0.12 s` as a scaling law.

---

## 5. Deliberate non-goals (still true after this increment)

* No automatic module selection: the caller names `named_modules()` entries.
* No hybrid search (`FHESurrogateSearch` still scores a terminal estimator).
* No hybrid registry promotion: `HEModelRegistry` gates one `server.zip`.
* No PBS-segment benchmark: the measured segment has no programmable bootstrap. A
  PBS-bearing segment's bootstrap keys are ~248 MB (Phase 6 measurement), so its keygen
  and memory profile are still unmeasured.

---

## 6. Honest gaps

1. **The gate compares only 5 rows** and only in the process that compiled the model.
2. **Encrypted equality is unverified** for hybrid models: no runtime exists yet.
3. **`HybridClient.forward` is untested against a live server**; the tests pin the refusal
   and the connection-refused path.
4. **The manifest's calibration block is empty** (`n_rows: None`): the bundle records
   profiles, not the calibration matrix — by design, since the inputset is plaintext client
   data, but a reader cannot reconstruct it.
5. **Module-level `n_bits` is global** in this increment; per-module `n_bits` is passed
   through to concrete as a dict, but no test covers the per-module mapping yet.
---

## 7. Hybrid runtime (P6.2b.2)

`hesurrogate/runtime/server/hybrid.py` speaks concrete's own hybrid contract, because the
client (`RemoteModule`) hardcodes it:

| Route | Fields | Response |
| :--- | :--- | :--- |
| `GET /list_shapes` | `model_name`, `module_name` (urlencoded body) | JSON shape keys |
| `GET /get_client` | + `input_shape` | `client.zip` bytes |
| `POST /add_key` | multipart `key` + the three fields | `{"uid"}` |
| `POST /compute` | multipart `model_input` + `uid` + fields | ciphertext bytes |

Two implementation facts were only visible by reading concrete's client:

1. **The GET fields travel as a body, not a query string.** `requests.get(url, data={...})`
   sends `application/x-www-form-urlencoded` in the body, so a handler that only reads
   `request.query_params` sees nothing and concrete reports "Couldn't get shapes from
   server". The routes accept both.
2. **The client's only mode is `remote`.** `HybridFHEModel.forward` defaults to
   `fhe="disable"` and *resets* every module's mode, so a client must pass
   `fhe="remote"` on every call; `disable`/`simulate` fail because the remote weights and
   private quantised modules are server-side.

### Key lifecycle

The contract is stateful: `/add_key` writes evaluation keys and `/compute` loads them by
`uid`. The runtime wraps `HybridFHEModelServer` with a policy — per-instance key directory,
`max_key_bytes` (512 MB default), `max_total_bytes` (4 GB), `max_keys` (1024),
`ttl_seconds` (3600, swept on every request) and `max_input_bytes` (16 MB) — and refuses
unknown model/module/shape (`404`), unknown or expired `uid` (`410`) and oversize payloads
(`413`). The ciphertext path never parses features: a body that is not a ciphertext fails
inside concrete's deserializer and is reported as a typed error.

### Measured

`benchmarks/p6b_hybrid_serving.py` → `benchmarks/p6b_hybrid_serving.json`. Same MLP, one
linear segment, `n_bits=4`, 10 rows, seed 0, local uvicorn.

| Quantity | Value |
| :--- | ---: |
| keygen + spec download (`init_client`) | 15.6 ms |
| evaluation keys on disk | 5,944 B |
| client spec (`client.zip`) | 2,878 B |
| ciphertext per row | 360 B |
| encrypt | 2.4 ms/row |
| server compute (warm, in-process) | 3.0 ms/row |
| decrypt | 0.8 ms/row |
| end-to-end 10 rows over HTTP | 100 ms |
| response ciphertext per row | 47,240 B |
| encrypted argmax vs simulated | identical |

The 47 KB response is the two-class output ciphertext at this parameter set — budget by
rows, not by input width. First calls pay key-file read plus circuit load (24.9 ms in the
cold measurement); the warm number is the honest throughput figure.

## 8. Encrypted gate and its scope

`tests/hybrid/test_hybrid_encrypted.py` (marked `fhe_execute`) starts the runtime on a
real socket, runs **two** clients with separate key directories (two keygens), executes
three rows each, and compares the encrypted argmax to the simulated decision computed in
the compiling process. Agreement is exact for this circuit. That is evidence for this
bundle, not a general equality claim: Phase 3's discipline still applies, and a
PBS-bearing segment gets its own tolerance.

## 9. Security posture, stated plainly

* `/add_key` accepts caller-supplied bytes. The caps and TTL bound the damage; they do not
  authenticate anyone. Deploy behind a gateway or a shared-token proxy, and never expose
  the runtime directly to the internet.
* Keys are public FHE parameters, not secrets; the private key never reaches the server.
* The bundle's manifest records target `os/arch/device`; the runtime does not yet enforce
  it (the standard split runtime does). Promising cross-architecture service would be
  wrong — recompile instead.
