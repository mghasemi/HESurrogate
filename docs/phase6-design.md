# Phase 6 — Split client/server serving runtime, control plane and dashboard

*What zero-trust serving means here, the decisions behind it, and what a run on this host
measured.*

Phase 5 explained a circuit on the client. Phase 6 makes the circuit **servable**: the
client holds the private key and the plaintext preprocessor, the server holds only
`server.zip`, and the two exchange serialized ciphertexts. Around that sits a development
control plane (plaintext search + registry views) and a single-file dashboard.

---

## 1. What lives here

| Path | Role | Boundary |
| :--- | :--- | :--- |
| `hesurrogate/runtime/protocol.py` | length-framed wire format (`HEF1`) | no backend import |
| `hesurrogate/runtime/client/` | `HEModelClient`: schema validation → transform → quantise → encrypt → decrypt → labels/probabilities | **client**; owns the private key |
| `hesurrogate/runtime/server/server.py` | `HEModelServer`, `RuntimePool`, target gate, thread policy | **server**; ciphertexts only |
| `hesurrogate/runtime/server/app.py` | FastAPI host: `GET /api/models`, `GET .../client-specs`, `POST .../predict-fhe`, `/api/policy` | server |
| `hesurrogate/runtime/server/policy.py` | the §6.4 exclusions as data, not missing endpoints | — |
| `hesurrogate/control/` | experiment runner, bundle-fidelity helper, process hop | plaintext search |
| `api/` | control plane: `POST/GET /api/experiments`, registry views, policy | plaintext |
| `webui/legacy/index.html` | the Phase-6 single-file dashboard (leaderboard, registry badges, experiment form), kept as the no-build fallback; superseded by the React SPA in `webui-design.md` | browser |
| `hesurrogate_mcp/` | MCP tools: four local tools (search, fidelity, compile status, policy) plus five HTTP-backed control-plane tools — see `api-design.md` | operator machine |

---

## 2. Decisions

### 2.1 The wire carries one ciphertext per row

The compiled circuit's input is a **single row**: a `(3, 4)` batch is refused by
concrete's own input validator (`Expected ... shape=(1, 4) but it's ... shape=(3, 4)`).
So `prepare_request` encrypts row by row and frames `evaluation_keys` plus N payloads with
explicit lengths. JSON + base64 was rejected: it inflates ciphertexts by a third and
happily accepts a plaintext feature matrix under the same content type.

`parse_request` refuses anything that is not exactly one frame (magic, version, count,
lengths, no trailing bytes). The server answers a non-multipart body with **415** and a
pointer to `prepare_request`, so "plaintext features posted by mistake" is a loud,
tested refusal rather than a 422 from a missing form field.

### 2.2 A client-specs download is a *client-only* bundle

`client-specs` serves one archive: `client.zip` + `preprocessor.joblib` + the schema-v2
manifest + a README. It deliberately omits `server.zip` and `quantized_model.joblib` —
clients need neither. `verify_he_bundle` grew an `allow_missing` parameter so the SDK can
verify a client-only extraction: every file that *is* present is checksum-checked and the
manifest digest still has to match. A tampered `client.zip` cannot reach the quantiser.

### 2.3 What decryption returns

`FHEModelClient.deserialize_decrypt_dequantize` returns the circuit's **outputs**, which
for a classifier are class probabilities (post-processing params are empty for the
catalogue estimators). The SDK therefore returns probabilities from `predict_proba` and
applies the argmax itself, using class labels carried in the bundle schema
(`task`/`classes` are metadata, not features).

### 2.4 Two gates before a circuit is served

* **Checksums**, always (`verify_he_bundle`), so a truncated or edited `server.zip` never
  loads.
* **Target hardware**, always: `configuration.fhe.target` (`os`/`arch`/`device`) must equal
  this host. A mismatch is `409`, not a runtime crash. This mirrors the Phase 4 registry's
  promotion gate.

### 2.5 Threads: one per worker, workers ≈ cores

Every PBS is CPU-bound and concrete already runs its own pool. `create_app` writes
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` unless already set, and reports
what it found. Running `workers × threads` above the core count makes latency worse; the
knob is documented instead of guessed at.

### 2.6 Compilation is main-thread only — so it moves to a process

Measured on this stack: compiling in any thread other than the process's main thread
raises

```
AttributeError: '_thread._local' object has no attribute 'stack'
```

concrete-python's tracer keeps `tag_context` in a thread-local initialised at import.
Starlette runs synchronous endpoints in a worker thread and MCP runs tools in anyio
worker threads, so **both** would hit this. The control plane therefore runs an experiment
in a spawned child process (`hesurrogate.control.worker.run_in_subprocess`), and the MCP
tools do the same for search and recompilation. A test pins the underlying failure so the
process hop is not mistaken for ceremony.

### 2.7 The control plane is plaintext and synchronous

`POST /api/experiments` fits, compiles and scores candidates with `fhe="simulate"` inside
one request, bounded by `LIMITS` (rows 10–2000, `n_bits` 2–8, `max_iter` ≤ 20, `cv` 2–5).
The leaderboard row labels every number with its mode: `accuracy_simulated`,
`accuracy_float` and `float_vs_simulated` are three different claims. Rows append to
`experiments.jsonl`; the dashboard reads the newest first.

### 2.8 Exclusions are data

`EXCLUDED_SERVER_WORKFLOWS` names live monitoring, row-level explain, retraining,
heterogeneous ensembling and recursive encrypted forecasting — each with the reason and
where it lives instead (client hooks, Phase 5, the optimisation plane, a single compiled
circuit, or repeated client requests). `GET /api/policy` returns the list, and a test
asserts no route is named after one of them. "Not implemented" and "refused by design"
look different on purpose.

---

## 3. Measured

Host: CPython 3.11.15, concrete-ml 1.9.0, 80 rows × 4 features, logistic regression
(`n_bits=4`). Source: `benchmarks/p6_serving.json`.

### 3.1 Artifacts and the encrypted roundtrip

| Quantity | Value |
| :--- | ---: |
| compile (fit → circuit) | 0.052 s |
| bundle register (save + verify) | 0.022 s |
| `client.zip` / `server.zip` | 2.7 KB / 2.4 KB |
| `preprocessor.joblib` / `quantized_model.joblib` | 0.9 KB / 2.3 KB |
| client keygen | 0.003 s (no PBS in this circuit) |
| serialized evaluation keys | 64 B |
| ciphertext per row (request) | 360 B |
| server first load | 0.061 s |
| server run | 1.9 ms/row |
| decrypt + dequantise | 0.8 ms/row |
| response ciphertext per row | 7.8 KB |
| agreement with `fhe="simulate"` | 1.0000 |

The response is ~22× the request ciphertext: the output ciphertext carries the full
2-class RLWE payload, the input is a 4-integer vector. It is the row count that should be
budgeted for, not the input width.

### 3.2 HTTP (same-process TestClient)

| Endpoint | Time | Bytes |
| :--- | ---: | ---: |
| `GET .../client-specs` | 9 ms | 4.4 KB |
| `POST .../predict-fhe` (10 rows) | 80 ms | — |

### 3.3 A PBS-bearing circuit (depth-3 tree, `n_bits=2`)

| Counter | Value |
| :--- | ---: |
| programmable bootstraps | 9 |
| secret / keyswitch / bootstrap keys | 40 KB / 62.5 MB / 248 MB |

Keygen for such a circuit is where the wall-clock goes; the linear circuit above has no
PBS, which is why its keygen and evaluation keys are trivial. Do not generalise the linear
numbers to trees.

### 3.4 Control plane

| Quantity | Value |
| :--- | ---: |
| process hop (spawn + import) | 0.65 s |
| experiment (2 candidates × 2 folds + refit, `n_bits` fixed) | a few seconds, dominated by compilation |

---

## 4. Deliberate non-goals

* **Live monitoring, server-side explain, retraining, stacking ensembles, recursive
  forecasting** — see `hesurrogate/runtime/server/policy.py` (§6.4).
* **Hybrid multi-segment FHE models.** A `HybridFHEModel` splits one network into several
  FHE segments executed through a server address; it is not a single terminal estimator,
  which is what every other phase — search space, compiler stage, bundle, fidelity report
  — is built around. Recorded as a separate, phase-sized item rather than bolted on here.
* **Authentication and TLS.** The runtime is intended to sit behind a gateway
  (`reverse-proxy-publishing` pattern); building an auth system into the FHE runtime is
  out of scope and would not change what the ciphertexts protect.
* **Key custody on the server.** The server never sees a private key; keys live in
  `key_dir`, which the SDK refuses to place inside the bundle.
* **Request queues and rate limits.** The endpoint is stateless; backpressure belongs to
  the proxy/worker configuration.

---

## 5. Honest gaps

1. **No encrypted latency claim.** The measured `1.9 ms/row` is for a linear circuit
   without PBS. A tree or network circuit pays bootstrapping per comparison/activation;
   measure before promising a latency budget.
2. **Keygen for PBS circuits is unbudgeted here.** Only circuit key *sizes* were measured
   (248 MB of bootstrap keys). Generating them takes seconds to tens of seconds.
3. **The control plane is single-tenant and unauthenticated.** It runs arbitrary searches
   on the host; treat it as a development tool.
4. **The dashboard's demo dataset is synthetic** (two Gaussian blobs generated in the
   browser). It exists to exercise the endpoint, not to demonstrate accuracy.
5. **The MCP fidelity tool recompiles the bundle**, and uses the same rows as calibration
   and as the report set; the result says so in `scope`.
6. **Per-row framing is simple, not optimal.** Batching at the circuit level would need
   circuits compiled for a fixed batch shape, which concrete-ml 1.9 does not expose for
   these estimators.
