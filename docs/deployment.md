# Deploying an FHE model

This page is the operator's view: which artifact goes where, what each side is allowed to
see, and what the services deliberately refuse to do. The design rationale is in the phase
notes; this page is the checklist.

## The two artifacts

A `.hebundle` directory is the unit of deployment. Everything in it is checksummed, and the
manifest records which file is which:

| File | Consumer | Contains |
| :--- | :--- | :--- |
| `preprocessor.joblib` | client | the fitted client-side pipeline (imputers, scalers, encoders) + the feature schema |
| `client.zip` | client | quantisation parameters and the concrete client specs |
| `server.zip` | server | the compiled circuit, as an **MLIR** export (portable across hosts of the same architecture) |
| `quantized_model.joblib` | development | the terminal estimator's fitted state, used by the re-compilation hook |
| `<name>.hebundle.manifest.json` | both | schema-v2 manifest: per-artifact SHA-256, provenance, known gaps |
| `rust/` (optional) | Rust server | `server.zip` + a generated `Cargo.toml`/`src/main.rs` scaffold (Phase 7.1) |

The split is the security property, not a packaging detail: `client_preprocessor` runs
**plaintext on the client**, `fhe_estimator` runs **encrypted on the server**, and nothing
else crosses the boundary. A server that receives features instead of ciphertexts is a
misconfiguration, not a deployment.

## Who holds which key

```
client                                    server
──────                                    ──────
keygen()  ──► secret key (never leaves)
          ──► evaluation keys ──────────► stateless; keys arrive with the request
transform(X) → quantise → encrypt
          ──► ciphertext payloads ─────► run(circuit, payloads)
          ◄── encrypted result ──────────
decrypt → dequantise → label
```

The split runtime is stateless by design: the evaluation keys travel with each request, so
one server process can serve many clients without holding any of their secrets. The
**hybrid** runtime (a model with server-side segments) is the exception — it owns a key
directory and therefore a key lifecycle: per-instance directory, per-key and total size
caps, a key count cap, and a TTL sweep on every request. Both rules come from the same
place: the private key never leaves the client.

## Running the services

```bash
# encrypted inference (stateless, one model per request path)
HESURROGATE_REGISTRY_ROOT=/srv/hesurrogate/registry \
  uvicorn --factory hesurrogate.runtime.server.app:_default_app --workers 4

# control plane: experiments, registry, verification, policy, dashboard
uvicorn api.main:create_control_plane --factory
```

| Route | Service | What it does |
| :--- | :--- | :--- |
| `GET /api/health` | runtime, control plane | liveness plus the loaded environment |
| `GET /api/policy` | runtime, control plane | the excluded server workflows, as data |
| `GET /api/models` | runtime | registered bundles this server can serve |
| `GET /api/models/{task}/{version}/client-specs` | runtime | the **client-only** archive (`client.zip` + preprocessor + manifest; no `server.zip`, no weights) |
| `POST /api/models/{task}/{version}/predict-fhe` | runtime | evaluation keys + ciphertext payloads in, ciphertexts out |
| `GET/POST /api/experiments` | control plane | launch and inspect a search |
| `GET /api/registry/{task}/{version}[/verify]` | control plane | registry records and a fresh checksum verification |

The runtime is a FastAPI app built by `create_app(root, threads=..., device=..., verify=...)`.
There is no implicit empty default root: a server that silently serves nothing is worse than
one that refuses to start.

## Gates a bundle must pass before it is served

1. **Checksums.** `verify_he_bundle` re-hashes every artifact against the manifest, and the
   manifest against its own digest. A flipped byte is refused, not logged.
2. **Architecture.** `server.zip` is machine code for one platform; the manifest records
   `os`/`arch`, and the registry's promotion path **blocks** a cross-architecture move
   rather than warning about it.
3. **Ciphertext format.** Only `concrete` bundles are accepted: on concrete-python 2.10 a
   TFHE-rs radix circuit compiles but cannot be simulated, executed or imported, so
   `HEModelBundle.save` refuses to package one (see the Phase 7 note).
4. **Size.** Request bodies are capped (`max_request_bytes`) and the client SDK caps row
   counts per request; a single oversized request must fail before the payload is parsed.

## What the server deliberately does not do

`hesurrogate.runtime.server.policy` records these as data, `GET /api/policy` publishes them,
and a test asserts that no route is named after one of them:

| Refused server-side workflow | Why | Where it lives instead |
| :--- | :--- | :--- |
| live drift monitoring | it needs plaintext traffic; the server only sees ciphertexts | client SDK hooks (`on_request` / `on_response`) |
| row-level explanations | permutation importance / PDP / ALE evaluate the model on plaintext features | `hesurrogate.explain`, on the development side, with `fhe="simulate"` |
| encrypted retraining | training is plaintext by construction and needs the features next to the circuit | the optimisation plane; retraining ships a new bundle |
| heterogeneous stacking | mixed voting needs plaintext model outputs and a post-processing step | compile the ensemble into one terminal circuit (e.g. a random forest) |
| recursive encrypted forecasting | latency multiplies per horizon step and rounding error accumulates unseen | repeated client requests, each independently verifiable |

## Operational notes that have cost real debugging time

* **Compilation only works in a process's main thread.** concrete-python's tracer keeps its
  `tag_context` in a thread-local; a FastAPI sync endpoint or an MCP tool runs in a worker
  thread and raises `AttributeError: '_thread._local' object has no attribute 'stack'`.
  Compile-bearing work goes through `hesurrogate.control.worker.run_in_subprocess`.
* **A failed compilation dumps `.artifacts/`** (MLIR, chosen parameters, environment,
  traceback) into the current directory. Keep it while diagnosing, never commit it.
* **`fhe="simulate"` is not encryption.** The runtime never answers with a simulated number:
  simulated diagnostics belong to the development side, and every report says which of the
  three modes produced a figure.
* **The compiled circuit takes one row per evaluation** in the split runtime; batching is a
  client-side loop, and the client SDK's `max_rows` is what bounds the blast radius of a
  malformed request.
* **`server.zip` is MLIR, not a shared library.** The Rust macro re-compiles it at build
  time, which is what makes the artifact portable. A bundle generated with a `via_mlir=False`
  export cannot be imported by the Rust crate at all.

## Verifying a deployment end to end

```python
from hesurrogate.bundle import load_he_bundle, verify_he_bundle

verdict = verify_he_bundle("/srv/hesurrogate/registry/iris/2026-01-01.hebundle")
assert verdict["verified"] and verdict["target"]["arch"] == "x86_64"

bundle = load_he_bundle("/srv/hesurrogate/registry/iris/2026-01-01.hebundle")
# The loaded pipeline is fitted but NOT compiled: the circuit is server.zip.
assert bundle.pipeline.is_compiled is False
```

and then, from the client side, the encrypted round trip described on the
[architecture page](architecture.md#3-never-conflate-the-three-claims): fetch
`client-specs`, `generate_keys`, `prepare_request`, post, `decrypt`. The response is
ciphertext until the client decrypts it — that is the whole point, and it is why a
"prediction" that arrives in plaintext from the server should be treated as a bug.
