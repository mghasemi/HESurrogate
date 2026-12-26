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
| `rust/` (optional) | Rust server | `server.zip` + a generated `Cargo.toml` / `build.rs` / `src/main.rs` / `README.md` crate (see {doc}`guides/interoperability`) |

The split is the security property, not a packaging detail: `client_preprocessor` runs
**plaintext on the client**, `fhe_estimator` runs **encrypted on the server**, and nothing
else crosses the boundary. A server that receives features instead of ciphertexts is a
misconfiguration, not a deployment.

## Who holds which key

```
client                                    server
──────                                    ──────
keygen()  ──► secret key (never leaves)
          ──► evaluation keys ──────────► either inline with the request,
                                          or stored and named by key_uid
transform(X) → quantise → encrypt
          ──► ciphertext payloads ─────► run(circuit, payloads)
          ◄── encrypted result ──────────
decrypt → dequantise → label
```

Two key modes, and the difference matters operationally. **Inline** keys travel with each
request and the server holds nothing, which is the stateless mode the split runtime was built
for. **Stored** keys (`POST /api/keys/{task}/{ref}`) are the public half only, written to
`keys/<user>/<task>/<version>/<uid>.ek` with a JSON binding of `(user, task, resolved version,
arch, bytes, sha256, timestamps)`; a request then names one with `X-Key-UID`. The binding is
enforced at inference, not merely recorded: a key from another version is a 409, another
user's key a 403, and a `key_uid` supplied together with an inline key a 409. Caps exist
because evaluation keys are large: `HESURROGATE_MAX_EVAL_KEY_MB` (512, enforced while
streaming), `HESURROGATE_MAX_KEYS_PER_TASK` (8), `HESURROGATE_KEY_TTL_HOURS` (24, `0`
disables). Multipart key uploads accept one `evaluation_keys`/`file`/`key` part only; extra
parts such as `secret_key` are 422 `unexpected-key-part`. The serving runtime caches
deserialized evaluation keys in a bounded in-memory LRU (`HESURROGATE_EVAL_KEY_CACHE_MB`,
default 256 MiB, `0` disables; dropped on model swap, never logged or written).

Federation provenance travels with a compiled bundle: a draft compiled through
`POST /api/bundles/{task}/{version}/compile` with `federation_aggregation=<id>` records
`configuration.federation` in the manifest (parties, card hashes, strategy/weights,
preprocessor policy/digest and `dp`: the full Gaussian block or the explicit string `"none"`).
`GET /api/bundles/{task}/{version}/run-config` exposes the block as `federation` and the
DP label as `differential_privacy` (`DP: ε=…, δ=…` or `DP: none`); `report.md` prints a
`Differential privacy: …` line and the gates verdict carries the same label. The DP block
protects only the released averaged parameter vector under a single release — it is not
per-row local DP, DP-SGD, DP trees or secure aggregation (see `docs/federation-design.md` §F3
and the multi-client guide).

The **hybrid** runtime (a model with server-side segments) is the other exception — it owns a
key directory and therefore a key lifecycle: per-instance directory, per-key and total size
caps, a key count cap, and a TTL sweep on every request. The standalone `serve_fhe` app keeps
its keys **in memory** (a restart drops them), which is honest for one bundle and a few
clients and wrong for a fleet. All of these follow from one rule: the private key never leaves
the client.

## Running the services

```bash
# control plane + serving plane in one process (what this project ships)
uvicorn api.main:create_app --factory --port 8013          # alias: create_control_plane
# docker compose -f docker/docker-compose.yml up hesurrogate-api   (/data volume, 1 worker)
# docker run -d -p 8013:8013 -v hesurrogate-data:/data mghasemi/hesurrogate:latest
#   (published linux/amd64 image: Web UI + API + serving on :8013; compose from repo root:
#    docker compose --profile prod up -d)

# serving plane only, from a registry of bundles (stateless, multi-worker OK)
HESURROGATE_REGISTRY_ROOT=/srv/hesurrogate/registry \
  uvicorn --factory hesurrogate.runtime.server.app:_default_app --workers 4

# one bundle, no control plane at all
HESURROGATE_BUNDLE=/srv/hesurrogate/registry/iris/2026-01-01.hebundle \
  uvicorn --factory hesurrogate.serve_fhe:_default_app --port 8001
```

The control plane runs **one** uvicorn worker: the job manager, the log ring buffer and the
runtime pool live in the process, so a second worker would own half the job records. Scale by
replicas over a shared registry, not by threads.

### API process environment variables

Storage: `HESURROGATE_API_HOME` (default `./var/hesurrogate-api`) is the process root;
`HESURROGATE_STATE_DIR` overrides where the legacy dashboard's `experiments.jsonl` lives
(default: the API home); `HESURROGATE_REGISTRY_ROOT` points at the bundle registry;
`HESURROGATE_HYBRID_ROOT` is the directory of `*.hybridbundle` entries mounted under
`/api/hybrid/<model>` (default `<root>/hybrid`).

Auth (see **Identity and access** below): `HESURROGATE_API_KEY` (shared break-glass key),
`HESURROGATE_REQUIRE_AUTH` (`1`/`true`/`yes` requires a credential), bootstrap
`HESURROGATE_ADMIN_USERNAME` / `HESURROGATE_ADMIN_PASSWORD`, `HESURROGATE_SESSION_TTL`
(seconds, default `604800` = 7 days), `HESURROGATE_SESSION_COOKIE_SECURE` (`1` adds the
`Secure` cookie flag behind HTTPS), and `HESURROGATE_API_CORS_ORIGINS` (comma-separated extra
origins; unset allows only localhost/127.0.0.1 on any port).

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `HESURROGATE_MODE` | unset | `dev` or `prod` makes the default job isolation `process`; otherwise it defaults to `thread` |
| `HESURROGATE_JOB_ISOLATION` | `thread` (or `process` under `MODE=dev|prod`) | `process` runs each heavy job in its own process group so Stop/deadlines can terminate it; `thread` is for embedded/test paths |
| `HESURROGATE_JOB_TIMEOUT_S` | `3600` | hard wall-clock deadline per job (`0` disables; enforced only under `process` isolation) |
| `HESURROGATE_JOB_STOP_GRACE_S` | `20` | seconds a paused/timed-out job gets to checkpoint before its process group is killed |
| `HESURROGATE_JOB_CANCEL_GRACE_S` | `2` | seconds a cancelled job gets before its process group is killed (`0` kills immediately) |
| `HESURROGATE_RATE_LIMIT` | off | `1`/`true`/`yes` enables per-client token buckets for job submissions and inference; buckets are per process |
| `HESURROGATE_RATE_LIMIT_JOBS_PER_MINUTE` | `60` | job-submission rate when rate limiting is enabled |
| `HESURROGATE_RATE_LIMIT_INFERENCE_PER_MINUTE` | `300` | inference-request rate when rate limiting is enabled |
| `HESURROGATE_API_CORS_ORIGINS` | unset | extra comma-separated CORS origins allowed to call the API |
| `HESURROGATE_SESSION_TTL` | `604800` | browser session lifetime in seconds |
| `HESURROGATE_SESSION_COOKIE_SECURE` | off | adds the `Secure` flag to the session cookie (enable behind HTTPS) |

Client-side `hesurrogate-client` key storage uses `HESURROGATE_KEY_KEK` /
`HESURROGATE_KEY_KEK_FILE` (KEK for envelope-encrypted keys) and the same
`HESURROGATE_MODE=prod` switch; see {doc}`guides/serving`.

Size/effort caps live next to the features they protect: `HESURROGATE_MAX_UPLOAD_MB` (256),
`HESURROGATE_MAX_EVAL_KEY_MB` (512), `HESURROGATE_EVAL_KEY_CACHE_MB` (256, `0` disables),
`HESURROGATE_MAX_KEYS_PER_TASK` (8), `HESURROGATE_KEY_TTL_HOURS` (24, `0` disables),
`HESURROGATE_MAX_MODELCARD_MB` (64), and `HESURROGATE_MAX_IMPORTS_PER_TASK` (32).

## Route inventory

The canonical reference is the OpenAPI document the app serves itself —
`/docs`, `/redoc`, `/openapi.json`. It cannot drift from the code, so it is the place to
check a path or a field. This table is the map of the *planes*; regenerate the full list with:

```bash
env -u PYTHONPATH ./.venv/bin/python -c "
from api.main import create_app
schema = create_app(mount_runtime=False).openapi()
for path, ops in sorted(schema['paths'].items()):
    print(','.join(m.upper() for m in ops), path)"
```

| Route (grouped) | Plane | What it does |
| :--- | :--- | :--- |
| `GET /api/health`, `GET /api/ready` | both | liveness; versions, target, linker and storage |
| `GET /api/policy` | both | the refused server-side workflows, as data |
| `GET/POST /api/auth/{login,logout,status,me,password,keys,audit}`, `…/users…` | both | accounts, hashed API keys, admin user management and the audit log |
| `GET /api/tasks`, `GET/POST/DELETE /api/tasks/{task}/shares…` | control | task discovery and sharing/roles |
| `GET /api/datasets/{task}`, `POST …/partitions`, `…/{partition}/preprocessing`, `…/preflight`, `…/eda-report[/{fmt}]` | control | upload partitions, tiered EDA, advisory FHE pre-flight |
| `GET …/{partition}/{preview,partition-drift,duplicates,sensitive-scan,encoding-preview}`, `PUT …/{target,ignored-columns}`, `POST …/encode-target` | control | dataset inspection, PII scan, encoding-width preview, drift, label encoding to a new partition |
| `POST /api/datasets/{task}/impute`, `…/clip-outliers`, `…/deduplicate` | control | materialised transforms with lineage |
| `POST /api/datasets/{task}/compare`, `…/linkage`, `GET …/cohort-report` | control | plaintext multi-partition cohort EDA, key discovery / exact-join diagnostics, Markdown/JSON/ZIP/PDF cohort report |
| `POST /api/sensitivity/{task}/{run,correlation-threshold}`, `GET …/correlation-matrix` | control | SensAprx sensitivity and correlation pruning |
| `POST /api/design/{initial-plan,suggest}`, `/latin-hypercube`, `/suggest-next` | control | LHS + GP-LCB experiment design |
| `POST /api/experiments/{task}/run`, `GET /api/experiments/catalog`, `…/partitions`, `…/{job_id}/leaderboard`, `POST …/baseline`, `…/resume` | control | FHE-aware search as a job |
| `POST /api/bundles/{task}/baseline`, `GET /api/bundles/{task}`, `POST …/{version}/compile`, `GET …/compile/{job_id}` | control | baseline training and compile-job status |
| `GET …/{version}/{manifest,summary,report.md,run-config}`, `POST …/verify`, `GET …/download/{artifact}` | control | inspect, verify and download bundle artifacts |
| `POST /api/evaluation/{task}/{nested-cv,compare,check}`, `GET …/versions`, `…/{version}/fidelity` | control | simulation-backed evaluation |
| `POST /api/explain/{task}/{version}/{global,sensitivity}`, `POST /api/reports/{task}/explain` | control | explainability (client side, plaintext or simulated) |
| `GET /api/reports/{task}/partitions`, `…/{job_id}`, `…/{job_id}/{filename}` | control | report jobs and generated artifacts |
| `POST /api/gates/{task}/{version}/evaluate` | control | five named verdicts before promotion |
| `POST/GET /api/federation/{task}/imports`, `GET/DELETE …/imports/{import_id}` | control | restricted `.modelcard` import (JSON + `.npz`, no pickle); import records include `schema_sha256`; F1 |
| `POST /api/federation/{task}/aggregate`, `GET …/{task}/aggregations[/{id}]` | control | plaintext aggregation draft (`mean`/`sample_weighted`/`forest_union`) with optional one-shot Gaussian DP (`dp`); compile via `POST /api/bundles/{task}/{version}/compile` with `federation_aggregation=<id>`; F2/F3 |
| `GET/POST /api/registry…`, `POST …/{promote,recompile,rollback}`, `POST/DELETE …/aliases…` | control | architecture-gated lifecycle, aliases, rollback |
| `GET/POST /api/projects…`, `GET/PATCH …/{project_id}`, `POST …/evidence` | control | hypotheses and append-only evidence |
| `GET /api/models`, `GET /api/models/{task}/{ref}/client-specs` | serving | what this server can serve; the **client-only** archive |
| `POST /api/keys/{task}/{ref}`, `GET /api/keys`, `DELETE /api/keys/{uid}` | serving | public evaluation keys, bound and capped |
| `POST /api/inference/{task}/{ref}/predict-fhe` | serving | ciphertexts + keys in, ciphertexts out |
| `/api/hybrid/{model}/…` | serving | concrete's own hybrid protocol, mounted per bundle |
| `GET /api/jobs…`, `PATCH`, `POST …/stop`, `GET …/logs`, `WS …/stream` | control | job inspection and control |
| `GET /api/logs` | control | global severity-filtered log view |

`GET/POST /api/experiments` and `GET /api/registry/{task}/{version}` are the **legacy dashboard**
surface kept by `api/routers/legacy.py` for the Phase-6 single-file dashboard
(`webui/legacy/index.html`); the domain routes above back the React SPA and are the ones to use.

## Client CLI and dataset encryption

The `hesurrogate-client` console script wraps `HEModelClient` on the client side:
`fetch-specs` → `keygen` → `upload-key` → `encrypt` → `predict` → `status`, with auth
from `HESURROGATE_API_KEY` or `--api-key-file` (the key is sent only as `X-API-Key`).
Encryption always happens on the client (never in a browser); `encrypt` writes a
ciphertext-only `.hepayloads` ZIP (`request.json` metadata + `row-NNNNNN.bin`
ciphertexts) and `predict` posts ciphertexts to `/api/inference/{task}/{ref}/predict-fhe`
and decrypts locally. See {doc}`guides/multi-client` for the transcript, container
rules and failure modes.

`server.zip` is never served to a client: `client-specs` carries `client.zip`, the preprocessor
and the manifest, and nothing else.

The runtime is a FastAPI app built by `create_app(root, threads=..., device=..., verify=...)`.
There is no implicit empty default root: a server that silently serves nothing is worse than
one that refuses to start.

## Identity and access

Three modes, chosen by environment, and the server picks the *least* convenient one that is
still secure by default for a localhost instance:

| Mode | Trigger | Behaviour |
| :--- | :--- | :--- |
| open | no `HESURROGATE_API_KEY`, no `HESURROGATE_REQUIRE_AUTH` | every `/api` endpoint except `/api/health` is reachable. The app logs a warning at startup saying exactly that — it is a dev mode, not a default to inherit. |
| shared key | `HESURROGATE_API_KEY=…` | every request must send `X-API-Key` (or a `Authorization: Bearer` token) with that value. One identity (`ci`), no per-user records. |
| accounts | `HESURROGATE_REQUIRE_AUTH=1` | per-user records; a session cookie (HttpOnly, `SameSite=strict`, CSRF-checked on mutations) or a per-user API key. Set `HESURROGATE_ADMIN_USERNAME` / `HESURROGATE_ADMIN_PASSWORD` to bootstrap the first admin; the process refuses to start with `REQUIRE_AUTH=1` and no credential. |

Per-user API keys are shown **once** at creation (`POST /api/auth/keys`), stored hashed, and
listed by prefix only. Passwords are scrypt with a per-password salt; login attempts are
rate-limited. `GET /api/auth/status` says which mode is active, `GET /api/auth/me` who you are,
and `POST /api/auth/password` rotates your own credential.

Ownership is separate from identity: tasks and projects carry ACL claims (`api/acl.py`), so a
valid session for another user does not read your dataset, your bundle or your evaluation key.
The audit trail is `audit/audit.jsonl` — append-only, one JSON object per deliberate action,
recording identity, task, sizes and SHA-256 digests. It never records a password, a key body or
a request payload.

Effort limits are configuration, not code: `HESURROGATE_MAX_UPLOAD_MB` for datasets,
`HESURROGATE_MAX_EVAL_KEY_MB` for evaluation keys, `HESURROGATE_EVAL_KEY_CACHE_MB` for the
server's deserialized-key LRU (256 MiB default, `0` disables),
`HESURROGATE_JOB_TIMEOUT_S` for compile and search jobs, and `HESURROGATE_RATE_LIMIT_*`
for the per-client request budget.

## Gates a bundle must pass before it is served

1. **Checksums.** `verify_he_bundle` re-hashes every artifact against the manifest, and the
   manifest against its own digest. A flipped byte is refused, not logged.
2. **Architecture.** `server.zip` is machine code for one platform; the manifest records
   `os`/`arch`, and the registry's promotion path **blocks** a cross-architecture move
   rather than warning about it.
3. **Ciphertext format.** Only `concrete` bundles are accepted: on concrete-python 2.10 a
   TFHE-rs radix circuit compiles but cannot be simulated, executed or imported, so
   `HEModelBundle.save` refuses to package one (experimental gate, blocked upstream — see
   {doc}`guides/interoperability`).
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
