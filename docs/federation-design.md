# Federation and the multi-client ecosystem — design note (phases F0–F6)

**Why this stage exists.** HESurrogate's first three plans built one pipeline: a single
plaintext training workspace compiles one circuit, and one client encrypts rows and calls
`/predict-fhe`. Several data-holding parties then asked the natural follow-up: can each party
train on its own data, send a *model* (not rows) to a coordinator, merge the models into one
circuit, and have every client infer under its own key? This note is the design record for the
fourth plan (`hesurrogate_federation_implementation_plan.md`, phases `F0`–`F6`). It is
appended to as each phase lands; §F0 below is the baseline audit, the contract freeze and the
first measurements.

## The shape of the system

```
party i:   plaintext data → train locally → export .modelcard (JSON + .npz, no pickle)
coordinator (plaintext):  validate cards → aggregate (mean | forest_union, optional DP)
               → SplitFHEPipeline → compile → gates → .hebundle → promote
server:    serves one circuit (server.zip); holds no keys and needs none to be deployed
client k:  client-specs (client.zip + preprocessor.joblib) → generate_keys() locally
           → upload its own public evaluation key → encrypt rows → POST /predict-fhe
           → decrypt locally
```

**Trust model.** The server sees ciphertexts and public evaluation keys only; the private key
never leaves a client. Training and aggregation are plaintext by construction: the coordinator
is a trust boundary and holds the parties' model state. The only privacy mechanism offered on
that side is optional differential privacy at the aggregation release point (F3), and it is
one-shot on the released parameters — not local DP and not DP-SGD.

## Decisions (chosen and rejected)

| Decision | Choice | Why |
| :--- | :--- | :--- |
| Where training happens | always plaintext, on each party | Concrete ML has no encrypted training path; the split forbids features on the server; `runtime/server/policy.py` refuses server-side retraining |
| Multi-party cryptography | none (no threshold / multi-key FHE) | `server.zip` is a single-key circuit; Concrete 2.10 has no threshold decryption, and TFHE-rs interop is already partially blocked (Phase 7.2) |
| How a circuit is shared across clients | one key-agnostic `server.zip`, keys per client | the compiled circuit is key-agnostic; `HEModelServer.run(evaluation_keys, payloads)` evaluates under the request's public key |
| Default key mode | independent key pairs per client | a shared key collapses all parties into one trust domain (any holder decrypts any ciphertext it obtains); the API accepts only evaluation keys, never a secret key |
| Model import format | `.modelcard` = `modelcard.json` + `arrays.npz` + `manifest.json`, `allow_pickle=False` | party uploads are untrusted: `pickle`/`joblib`/`cloudpickle` can execute arbitrary code on load, so they stay on internal bundle artifacts only |
| Merging estimators | family-specific: parameter mean for linear/torch_state; tree **union** into one random forest | trees cannot be averaged; a forest is a supported terminal and compiles to one circuit. Separately compiled circuits cannot be fused (the server cannot decrypt and `policy.py` excludes heterogeneous stacking/voting) |
| Shared preprocessing | one shared `client_preprocessor` (`preprocessor_sha256` checked per card) | without a single fitted preprocessor there is no single split pipeline and "same features" is unverified |
| Differential privacy | opt-in Gaussian mechanism on the released averaged parameters only; refused for `forest_union` | minimal and safe: L2-clipped per-party contribution, noise calibrated to (ε, δ), full DP block in provenance. Not per-row local DP, not DP-SGD, not DP trees |
| Provenance | `federation.json` in the aggregation record; `configuration.federation` in the bundle manifest | which parties, which card hashes, which strategy/weights, and whether DP was applied must travel with the model |
| Encrypted dataset upload | deliberately absent | the only encrypted artifact that crosses the boundary is per-request inference traffic, produced by `HEModelClient` on the client |
| Browser-side encryption | deliberately absent | would require client model weights and a secret key inside the page |

## F0 — baseline verification and frozen contracts

### What already existed (pinned, not rebuilt)

| Capability | Where | Status |
| :--- | :--- | :--- |
| Key generation + upload | `HEModelClient.generate_keys()` / `evaluation_keys()`, `POST /api/keys/{task}/{ref}` | existed; now pinned for two independent clients by F0.1 |
| Encrypted serving | `POST /api/inference/{task}/{ref}/predict-fhe` | existed; key-agnostic circuit confirmed |
| Client access / row encryption | `HEModelClient.prepare_request()` per row; Inference page ciphertext console | existed; file/CLI path is F4 |
| Model import + aggregation + DP | — | new work in F1–F3 |

### Measured on this host (2026-12-23)

Circuit: depth-3 `DecisionTreeClassifier`, `n_bits=4`, 4 features, 60 rows — **36
programmable bootstraps**. Tier-2 (`fhe_execute`) numbers, single process, CPU.

| Check | Result |
| :--- | :--- |
| Keygen, two independent clients | **0.46 s** each (`KeySetCache: miss`, separate key dirs) |
| Serialized evaluation key per client | **37,731,224 B** each; the two byte strings differ |
| Key-set directory name | identical for both clients (derived from the circuit), so the directory label is not a key identity — compare key bytes, not `key_set_id` |
| `EvaluationKeys.deserialize` (median of 7) | **42.9 ms** (min 41.7, max 43.6) |
| `HEModelServer.run`, 1 row (median of 5) | **335.3 ms** |
| `HEModelServer.run`, 3 identical payloads (median of 5) | **1,026.4 ms** |
| Derived per-extra-payload evaluation cost | **~345 ms**; the fixed part of a call is inside noise |
| Serialized-key deserialization share | **12.8 %** of a 1-row call; on a 3-row call 3 × 42.9 = **128.7 ms (12.5 %)** because `HEModelServer.run` passes the serialized key once per payload |
| Two-key matrix (runtime) | both clients decrypt exactly `predict_proba_with(..., fhe="simulate")`; labels equal `predict_simulate` |
| Cross-key use | client A's ciphertext evaluated with client B's public key does not decrypt to the simulated probabilities (garbage, or an error) |
| Linear 4-bit logistic circuit | **64-byte** evaluation key and 0 PBS — key-independence tests on it prove nothing, hence the tree circuit above |

The API binding matrix (fast tier, fake key bytes) is also pinned: two users and two keys on
one task/version; foreign `key_uid` → **403**; `key_uid` + inline keys → **409**; key bound to
another version → **409**; unknown key → **404**; oversized key → **413**; each user's listing
shows only its own key; a foreign key description is 403.

Tests: `tests/runtime/test_multiclient_runtime.py` (Tier 2) and
`tests/api/test_multiclient_keys.py` (fast matrix + Tier-2 two-client inference).

**Measured trap:** a fast-tier test that sends a malformed payload into `/predict-fhe` reaches
`HEModelServer.run` in a FastAPI worker thread, which imports/loads concrete there and leaves
the main thread without the tracer's thread-local `stack`; a later main-thread compile in the
same pytest process then fails with `AttributeError: '_thread._local' object has no attribute
'stack'`. The fast matrix therefore exercises ownership via the key routes, and the
real own-key path is asserted in the Tier-2 test.

### F0.2 decision — evaluation-key load is worth fixing in F5.3

Deserializing the serialized evaluation key costs 42.9 ms and `HEModelServer.run` does it
**once per payload** (the loop calls `FHEModelServer.run(payload, serialized_keys)`), so a
3-row request pays 3 × 42.9 = 128.7 ms (12.5 % of the call). It is not dominant at this circuit
size, but it is linear in batch size and trivially avoidable. F5.3 will deserialize once per
request and add a bounded in-memory cache keyed by the SHA-256 of the key bytes (cap
`HESURROGATE_EVAL_KEY_CACHE_MB`, default 256, 0 disables, cleared on model swap, never logged
or persisted), then re-measure this table. No code changes in F0.

### Frozen `.modelcard` interchange format (v1)

A `.modelcard` is a ZIP archive uploaded by a party; the coordinator parses it **without
unpickling anything**. Unknown `schema_version` values are refused.

```
modelcard.json   schema_version: "1"
                 family: "linear" | "tree" | "torch_state"
                 feature_names: [str, ...]   (order is significant)
                 dtypes: ["float64", ...]
                 n_features: int
                 hyperparams: {...}
                 party_id: str
                 created_at: ISO-8601
                 preprocessor_sha256: str | null
                 arrays: {logical_name: {dtype, shape}}
arrays.npz       named NumPy arrays (numeric dtypes only; object arrays refused)
manifest.json    {"schema_version": "1",
                  "files": [{"path": "", "bytes": int, "sha256": str}, ...]}
```

Validation rules (enforced when F1.1 lands): zip member allow-list (`modelcard.json`,
`arrays.npz`, `manifest.json` only); no `.pkl`/`.joblib`/`.pt` member; `np.load(...,
allow_pickle=False)` plus an explicit object-dtype refusal; declared shapes checked before
allocation; per-file SHA-256 checked against `manifest.json`; total size cap
`HESURROGATE_MAX_MODELCARD_MB` (default 64); zip-slip member names refused.

Array names per family (as implemented in `hesurrogate/federation/model_card.py`):

| Family | Arrays + hyperparams |
| :--- | :--- |
| `linear` | `coef` `(n_outputs, n_features)` float, `intercept` `(n_outputs,)` float, `classes` for classifiers; `hyperparams.task` = `classifier`/`regressor` |
| `tree` | per tree `tree.<i>.children_left`, `.children_right`, `.feature` (int64), `.threshold`, `.impurity`, `.weighted_n_node_samples` (float), `.n_node_samples` (int64), `.value` `(n_nodes, n_outputs, n_classes)` (float), plus `classes` for classifiers; `hyperparams` = `task`, `n_trees`, `n_outputs` (v1 single-output) |
| `torch_state` | one array per state-dict tensor (`0.weight`, `0.bias`, ...) plus `hyperparams.architecture` = list of `{"type": "Linear", "in_features", "out_features", "bias"}` / `{"type": "ReLU"}` entries for a plain `torch.nn.Sequential` (no Brevitas module — P8.1 persistence gap is a named refusal) |

## F1 — restricted model interchange and import

**What landed.** `hesurrogate/federation/` (`model_card.py`, `adapters.py`), `api/federation.py`
and `api/routers/federation.py` mounted in `api/main.py`:

- `.modelcard` v1 validation: ZIP member allow-list (`modelcard.json`, `arrays.npz`,
  `manifest.json` only — a `.pkl` member is refused by name), zip-slip member names refused,
  manifest byte count + SHA-256 per member, `schema_version` required and checked, feature
  schema (unique non-empty names, numeric dtypes, one dtype per name), family-specific array
  layout, `NaN/inf` refusal, object arrays refused before `np.load` (`allow_pickle=False`),
  declared array shapes byte-budgeted **before** any array is allocated, `.npy` headers
  cross-checked against the declared dtype/shape. `preprocessor_sha256` is null or 64 lowercase
  hex.
- Storage: `$HESURROGATE_API_HOME/federation/<task>/imports/<import_id>/` holds the validated
  archive unpacked (`modelcard.json`, `arrays.npz`, `manifest.json`) plus `upload.json`
  (uploader, time, archive SHA-256, bytes, original filename). Staging directory then
  `os.replace`; a refused upload leaves nothing on disk. Caps:
  `HESURROGATE_MAX_MODELCARD_MB=64` (streamed 413), `HESURROGATE_MAX_IMPORTS_PER_TASK=32`
  (409). Routes: `POST/GET /api/federation/{task}/imports`,
  `GET/DELETE /api/federation/{task}/imports/{import_id}`; task ACL via `task_access`
  (viewer reads, editor writes; a stranger gets 404, not 403); audit events
  `federation.import` / `federation.import.delete`.
- Adapters: `linear` (coef/intercept/classes), `tree` (structural node arrays for a single
  `DecisionTree*` or `RandomForest*`, `n_trees` recorded), `torch_state` (plain
  `torch.nn.Sequential` of Linear/ReLU as a state dict + architecture descriptor; Brevitas
  modules refused with a named error). `card_to_estimator` rebuilds plain scikit-learn/torch
  objects; `card_to_fhe_estimator(card, X, n_bits=...)` builds the fitted Concrete ML wrapper
  via concrete's own `from_sklearn_model` (no private quantisation calls).
- `import hesurrogate.federation` and `import api.federation` import neither `concrete` nor
  `torch` (subprocess `sys.modules` tests pin it).

**Observed while validating the bridge (2026-12-23).** Rebuilding a tree card from structural
arrays gives `predict`/`predict_proba` identical to the original float tree
(`predict_proba` atol 1e-12), and `card_to_fhe_estimator` returns a fitted wrapper. Compiled
with `n_bits=4`, simulated tree predictions can differ from the float tree on individual rows —
that is quantisation, not a round-trip defect, and it is why F2's equivalence claims compare
aggregated float models, not simulated circuits.

Tests: `tests/federation/test_model_card.py` (13), `tests/federation/test_adapters.py` (8,
one `fhe_compile` for the linear compile path), `tests/api/test_federation_imports.py` (5).
Fast tier 434 → **459**, Tier-2 14 → **15**, total 474 collected.

## F2 — aggregation, preprocessor policy and bundle hand-off

**What landed.** `hesurrogate/federation/aggregate.py` (`FederatedAggregator`,
`AggregationResult`, `schema_sha256`, `identity_preprocessor_sha256`,
`preprocessor_sha256`, `check_preprocessor_match`), `hesurrogate/bundle/he_bundle.py`
(`HEModelBundle.federation` → manifest `configuration.federation`,
`verify_federation_block`), `api/federation.py` (`aggregation_job`,
`compile_aggregation`, draft storage under `federation/<task>/aggregations/<id>/`) and the
routes in `api/routers/federation.py`:

- `POST /api/federation/{task}/aggregate` — body `strategy` (`mean` / `sample_weighted` /
  `forest_union`), optional `import_ids` (default all stored imports), `weights` keyed by
  `party_id` for `sample_weighted`, `preprocessor` policy, `n_bits` (2–8), `partition`
  (default `train`). Runs in a spawned child process main thread (Concrete tracing); returns
  the draft record (201). Fewer than two imports → 409; unknown import → 404; schema /
  preprocessor / weights / family refusals → 422 with the reason in the detail.
- `GET /api/federation/{task}/aggregations` and `GET .../aggregations/{aggregation_id}`.
- Draft directory: `federation.json` (the provenance block: strategy, parties with
  `import_id` + `import_sha256` + normalised `weight`, `schema_sha256`, feature schema,
  preprocessor policy + `preprocessor_sha256`, `dp: "none"`, `n_bits`, quantisation partition
  + sha, `aggregated_modelcard_sha256`, aggregated model summary, code version, timestamp,
  requester) + `aggregated.modelcard` (the merged card) + `preprocessor.joblib` (the shared
  client preprocessor record). A refused aggregation writes nothing.
- **Compile hand-off uses the existing bundle route**: `POST /api/bundles/{task}/{version}/compile`
  now accepts `federation_aggregation=<aggregation_id>`. It validates the draft exists
  (404) and the version is free (422), then runs the normal `FHECompilerStage` →
  `HEModelBundle` → `HEModelRegistry.register` flow with `configuration.federation` set to
  the draft document; `verify_he_bundle` checks the block structurally
  (`verify_federation_block`: required fields, party import hashes, digest shapes, DP marker)
  but never requires the original imports to still exist — the block is immutable provenance.

**Aggregation semantics (measured by tests).**
- `mean` of two linear cards equals the manual coefficient/intercept average and reproduces
  a manually averaged logistic model (`predict` exact, `predict_proba` atol 1e-12).
  Cards are processed in `party_id` order and no RNG is used; reversing the input order gives
  identical arrays and party order.
- `sample_weighted` normalises declared weights (1:3 → 0.25/0.75) and refuses missing/extra/
  non-positive/NaN weights; weights supplied to `mean` are refused.
- Schema gate: differing `feature_names` (order or names) or `dtypes` refuse with the
  differing parties listed; feature width is part of that gate so a tree union cannot mix
  feature spaces. Task, class labels and parameter shapes are checked too.
- `forest_union` concatenates trees (depths may differ); the aggregated model is a scikit
  `RandomForest*` whose `predict_proba` equals the mean of the party trees' probabilities.
  On a separable 2-feature problem the union compiles at `n_bits=4` and simulated labels
  equal the float union's labels (one `fhe_compile` test).
- `torch_state` mean works in the core (identical `Sequential` architecture, parameter mean
  equals a manually averaged module). **Gap:** the API draft still goes through
  `card_to_fhe_estimator`, which refuses `torch_state` — compiling an aggregated torch card
  needs the neural adapter integration, deliberately deferred.

**Preprocessor policy (never fitted on party data).** Three coordinator policies:
- `identity`: no transform (`FunctionTransformer`); digest `identity_preprocessor_sha256(names, dtypes)`.
- `fit`: fit `StandardScaler`/`MinMaxScaler` once on a coordinator-owned partition;
  digest `preprocessor_sha256(transformer)` = SHA-256 over
  `b"hesurrogate-federation-preprocessor-v1:fitted:<Class>:" + pickle.dumps(obj, protocol=4)`.
- `supplied`: reuse the `preprocessor.joblib` of an existing registered bundle named by
  `source_version`; digest is `preprocessor_sha256(pipeline)` of the stored sklearn
  `Pipeline`. **Rejected:** a generic joblib upload route — unpickling untrusted joblib is
  exactly what F1 forbids, and a coordinator that already holds a fitted joblib can load it
  through the library/core API instead.
Any card whose non-null `preprocessor_sha256` differs from the chosen digest refuses the
aggregation (422, naming the party and both digests); cards with `preprocessor_sha256: null`
are accepted and listed under `preprocessor_declarations.undeclared`. Coordinator partition
columns must match the card feature schema in order.

**Tests.** `tests/federation/test_aggregate.py` (10, one `fhe_compile`) and
`tests/api/test_federation_aggregate.py` (6: draft + compile hand-off, sample-weighted + fit
policy, supplied policy, refusal matrix, forest union draft, federation-block verification).
Fast tier 459 → **474**, Tier-2 15 → **16**, total 490 collected.

## F3 — minimal opt-in differential privacy at the aggregation boundary

**What landed.** `hesurrogate/federation/dp.py` (`DpError`, `gaussian_delta`,
`calibrate_gaussian`, `achieved_epsilon`, `report_guarantee`, `clip_parameters`,
`privatise_average`, `dp_label`), wired into `FederatedAggregator(dp=...)`, the aggregate
request (`DpPolicy`), provenance, bundle manifest and report/gate surfaces.

**Mechanism (v1, one-shot).** Analytic Gaussian mechanism (Balle & Wang 2018) on the
released parameter vector for `linear` and `torch_state` averages:
- each party's parameter arrays (`coef` + `intercept` for linear; every state-dict tensor for
  torch) are flattened in sorted key order and **jointly clipped to L2 norm `C`**;
- the weighted average has L2 sensitivity `Δ = 2 C max_i w_i` (uniform `2C/n_parties`);
- independent `N(0, σ²)` noise is added to every released coordinate with `σ` calibrated by
  bisection so the analytic Gaussian `δ(ε, σ, Δ) ≤ δ` (minimal `σ` to numerical tolerance);
- the evaluator (`achieved_epsilon`) inverts `δ(ε, σ, Δ) = δ` back to ε, and the DP block
  records the achieved check (`delta`, `achieved_epsilon`, `delta_le_requested`).

Measured examples (tests, 2026-12-23): `ε=1.0, δ=1e-5, Δ=1.0 → σ=3.7306` (the classical
`sqrt(2 ln(1.25/δ))/ε` bound would give ≈4.84, so the analytic calibration is tighter),
achieved ε = 1.000, `δ(ε, σ)` = 1.0e-5; `ε=0.5, δ=1e-6, Δ=1 → σ=8.0576`; `ε=2.0, δ=1e-5,
Δ=1.5 → σ=2.9907`. `δ(ε, σ, Δ)` decreases with both `σ` and `ε`; `σ` scales linearly with
sensitivity. Huge budgets whose required `σ` underflows float precision (e.g. `ε=1e30`) are
refused rather than returning a meaningless noise scale. Seedable (`seed=`) for tests; the
default is NumPy's OS-entropy generator (`seed` recorded as `"os_entropy"`).

**API rules (`DpPolicy`: `enabled`, `epsilon`, `delta=1e-5`, `clip_norm=1.0`, `seed`).**
- default off; provenance records `"dp": "none"` explicitly (never omitted);
- `forest_union` + DP → 422 ("no DP tree mechanism is implemented in v1");
- `enabled` without `epsilon` → 422; `epsilon ≤ 0`/non-finite → 422; `delta ≤ 0` → 422;
  `delta ≥ 0.1` → 422; `delta ≥ 1/n_parties` → 422 (only binds for n > 10 because of the
  0.1 cap); `clip_norm ≤ 0`/missing → 422; invalid `seed` → 422;
- single party + DP → 422 with `X-Reason: dp-single-party` (a non-DP single party stays 409);
- full block recorded in `federation.json` and the bundle manifest
  `configuration.federation.dp`: `mechanism: "gaussian"`, `accountant: "analytic-gaussian"`,
  `epsilon`, `delta`, `clip_norm`, `sensitivity`, `sigma`, `n_parties`, `max_weight`,
  `clipped_parties`, `seed`, `check: {delta, achieved_epsilon, delta_le_requested}`;
- surfaces: `GET /api/bundles/{task}/{version}/run-config` → `differential_privacy`;
  `report.md` carries a `Differential privacy: …` line; `/api/gates/.../evaluate` returns
  `differential_privacy`; the format is `DP: ε=…, δ=…` or `DP: none` (the federated bundle's
  `known_gaps` also states that DP covered the released parameters only).

**Guarantees and non-guarantees (plan F3.3).** This protects the **released averaged parameter
vector** against inference about an individual party's contribution under a **single**
release. It is **not** per-row local DP, **not** DP-SGD, **not** DP trees, and **not** secure
aggregation: the coordinator still sees every party's model state in plaintext, and local
training / a party's own model are outside the guarantee. Repeated aggregations are separate
releases; composition accounting across them is the operator's responsibility in v1.

**Tests.** `tests/federation/test_dp.py` (8), four DP cases added to
`tests/federation/test_aggregate.py` (now 14, one `fhe_compile`), two DP API cases added to
`tests/api/test_federation_aggregate.py` (now 8: DP draft + compile + run-config/report/gates
label, refusal matrix). Fast tier 474 → **488**, Tier-2 16, total 490 → **504** collected.

## F4 — client CLI, dataset/row encryption, batch inference

**What landed.** `hesurrogate/federation/cli.py` (console script `hesurrogate-client`,
declared under `[project.scripts]` in `pyproject.toml`), SDK additions in
`hesurrogate/runtime/client/client.py` (`encrypt_rows`, `predict_batch`,
`write_hepayloads`, `load_hepayloads`, module-level `read_hepayloads`,
`HEPayloadsError`, `HEPAYLOADS_SCHEMA_VERSION`), the Inference-page copyable snippet
updated with the CLI commands and `.hepayloads` format, and
`docs/guides/multi-client.md`.

**CLI subcommands (all wrap `HEModelClient`, no browser encryption).**
- `fetch-specs --api URL --task T --ref R --out DIR` — GET the client-only archive,
  validate the exact allow-list (`client.zip`, `preprocessor.joblib`, `manifest.json`,
  `README.txt`), unpack into a staging dir and rename; refuses traversal/extra members,
  missing required members, and a non-empty `--out`.
- `keygen --specs DIR [--force]` — generate/reuse the key pair locally; prints key dir
  and key-set id, never private key material.
- `upload-key --api URL --task T --ref R --specs DIR --key-uid-out FILE` — POST
  `evaluation_keys()` only as `application/octet-stream`; records `key_uid` metadata in
  JSON and prints it; refuses if no key set exists.
- `encrypt --specs DIR --csv FILE --out FILE.hepayloads` — write the ciphertext-only
  container; metadata JSON printed, no feature values.
- `predict --api URL --task T --ref R --specs DIR --csv FILE --out out.csv
  [--key-uid UID] [--proba] [--chunk-size N]` — chunked encrypt → multipart POST
  (`key_uid` field or inline `evaluation_keys` part) → local decrypt → CSV with
  `prediction` (and `proba_<class>` columns with `--proba`, classifier only).
- `status --specs DIR` — local health + schema hash; never touches key material.
Auth: `HESURROGATE_API_KEY` env or `--api-key-file FILE`; sent only as `X-API-Key` and
never printed (verified for success and HTTP-error paths).

**`.hepayloads` container.** ZIP of `request.json` plus `row-NNNNNN.bin` ciphertexts.
`request.json` carries exactly `schema_version` (`"1"`), `schema_sha256` (canonical
hash of task/classes/n_features/feature_names), `key_set_id`, `row_count`,
`created_at`, `task_name`, `model_version`. The reader validates an exact member
allow-list (any extra member — e.g. a plaintext CSV or pickle — is refused by name),
no duplicate names, no directories, no encrypted zip members, a 1 GiB uncompressed
cap, JSON shape/types with no unknown fields, every row present and non-empty, and ZIP
CRC/central-directory integrity (truncated archives fail). `load_hepayloads` binds the
archive to the loaded client's schema hash, task, model version and key set.

**Batch helpers.** `encrypt_rows(X)` chunks inputs larger than `max_rows` into
`max_rows`-sized batches and returns one ciphertext per row in order;
`predict_batch(X, send, chunk_size=None, proba=False)` streams chunks (one
`EncryptedRequest` per chunk, immediate decryption; `chunk_size` must be `1..max_rows`),
returning labels, probabilities or regression values. `max_rows` is a per-chunk/per-
request bound, not a dataset bound.

**Tests.** `tests/federation/test_cli.py` (7 fast: parser/entry point, status, fetch
specs extraction/refusals/auth/HTTP error, keygen reuse/force, upload-key payload +
uid file, encrypt, predict labels/proba/transport/HTTP error) and 6 new client tests in
`tests/runtime/test_client.py` (5 fast with a stub CPU client for chunking, batch
streaming, container round-trip/binding/refusals/byte cap; 1 `fhe_execute` real
encrypted batch + container round-trip). Fast tier 488 → **500**, Tier-2 16 → **17**,
total 504 → **517** collected.

## F5 — multi-client serving, key lifecycle and evaluation-key caching

**What landed.** Extended `tests/api/test_multiclient_keys.py` (third-user 403s, admin
key-ownership behaviour, cross-version 409, multipart secret-key refusal),
`api/routers/keys.py` (single evaluation-key multipart part only; extra parts →
422 `unexpected-key-part`, two key parts → 422 `missing-key-part`),
`hesurrogate/runtime/server/server.py` (bounded LRU of deserialized
`concrete.fhe.EvaluationKeys`, keyed by SHA-256 of the serialized bytes; lazy
`deserialize_evaluation_keys`; `HESURROGATE_EVAL_KEY_CACHE_MB` default 256 MiB, 0
disables; `clear_eval_key_cache` on `RuntimePool` swap; metadata-only cache stats),
`tests/runtime/test_server_key_cache.py` (6 fast tests), the guide sections in
`docs/guides/multi-client.md`, and `benchmarks/p9_federation.py` →
`benchmarks/p9_federation.json` (serving measurements; F6.5 extends the script).

**Decisions.**
- **Cache is keyed by the serialized-key digest and accounted in serialized bytes**;
  digests and key bytes are never logged or written, and the public stats dict exposes only
  entry/byte/hit/miss/skip/eviction counters and limits.
- **Disabled means unchanged**: `HESURROGATE_EVAL_KEY_CACHE_MB=0` passes serialized bytes to
  `FHEModelServer.run` exactly like the pre-F5.3 path (verified with a fake parser: zero
  parse calls, bytes reach the deployment server).
- **Over-cap keys are parsed per request but not retained** (`skips`), so a single huge key
  cannot blow the cap or evict useful entries silently.
- **Model swap drops the old cache**: `RuntimePool.server` calls
  `clear_eval_key_cache()` on the replaced server before constructing the new one, and the
  new server starts with empty counters.
- **Secret-key upload guard is a workflow refusal, not format validation**: multipart key
  uploads accept exactly one `evaluation_keys`/`file`/`key` part and refuse any other part
  by name; the raw `application/octet-stream` form remains opaque (Concrete rejects invalid
  key bytes at execution), and the SDK/CLI expose no private-key upload path.
- **Admin ownership**: `/api/keys` lists only the caller's own keys even for admins, while
  an admin may `GET`/`DELETE` any key by uid and may evaluate with another user's
  `key_uid` (route ownership check bypasses for admins). Non-admin foreign key use is 403.

**Measured (this host, 2026-12-23; `benchmarks/p9_federation.json`).** Circuit:
depth-3 `DecisionTreeClassifier`, `n_bits=4` (36 PBS), 4 features; two independent clients,
2 rows each; labels match simulation for both clients.

| Quantity | Value |
| :--- | ---: |
| compile / register | 0.4017 s / 0.0301 s |
| bundle bytes (client.zip / preprocessor / quantized / server.zip) | 4,853 / 946 / 6,837 / 3,261 B |
| keygen (client-a / client-b) | 0.5189 s / 0.5570 s |
| serialized evaluation-key bytes (each client) | 37,731,224 B |
| per-row encrypt, client-a / client-b | 55.8–70.4 ms / 57.8–72.7 ms |
| per-row HTTP round trip incl. key parse+load (first), then cached (second) | 1,261.8 → 140.9 ms (a); 294.9 → 180.2 ms (b) |
| per-row decrypt, client-a / client-b | 1.2–1.11 ms / 1.28–1.15 ms |
| `EvaluationKeys.deserialize` median (3 runs) | 45.6 ms |
| direct `HEModelServer.run` first (miss, key parse) vs cached (same row) | 351.0 ms vs 225.6 ms (ratio 0.643) |
| cache stats after that run | 1 entry, 37,731,224 B, limit 268,435,456 B, 1 hit, 1 miss |

The 45.6 ms parse (close to F0's 42.9 ms) is about 20% of a cached 1-row direct run
(225.6 ms), which is what justified F5.3; the first-vs-cached difference (351.0 → 225.6 ms)
also includes runtime warm-up, so the parse share is the conservative number to quote.

**Tests.** `tests/runtime/test_server_key_cache.py` (6 fast: disabled path, parse-once/hit
reuse, LRU eviction under a byte cap, over-cap skip + metadata-only stats, env parsing /
refusals, pool swap clears cache); `tests/api/test_multiclient_keys.py` fast test extended
with third-user 403s, admin describe/list behaviour, cross-version 409, multipart
secret-key/multiple-part 422s (Tier-2 two-client inference unchanged and re-run passing).
Fast tier 500 → **506**, Tier-2 17, total 517 → **523** collected.

## F6 — documentation, Federation UI, benchmark snapshot, tracker sync

**What landed.**
- **F6.1** `docs/federation-design.md` (why the stage exists, trust model, chosen/rejected
  decisions, F0–F6 measured tables, deliberate non-goals and honest gaps).
- **F6.2** `docs/guides/multi-client.md` rewritten as the operator + client walkthrough:
  party `.modelcard` export → coordinator import → aggregate (mean/weighted/forest_union,
  with/without DP) → compile draft → gates → promote → per-client `fetch-specs`/`keygen`/
  `upload-key`/`encrypt`/`predict`/`status` transcript; DP parameter guide and
  guarantees/non-guarantees; independent-vs-shared key table; failure-mode/refusal table.
- **F6.3** synced `docs/deployment.md` (federation route table + provenance/DP note),
  `docs/architecture.md` (federation plane paragraph + package row), `README.md`,
  `docs/index.md`, `docs/api/index.md`, `docs/webui-design.md` (page map + F6.4 section),
  `AGENTS.md`.
- **F6.4** `webui/src/pages/Federation.tsx` + `webui/src/api/federation.ts` (+ types in
  `api/types.ts`): imports table (party, family, schema hash, bytes, uploader, time), upload
  `.modelcard` with validation errors surfaced, aggregation form (strategy, party weights for
  `sample_weighted`, DP toggle with ε/δ/clip and inline scope warning, import selection),
  aggregation drafts with provenance + DP badge + JSON preview, and compile hand-off
  (`federation_aggregation=<id>` on the bundles compile route) with job polling and links to
  Model Bundles / Jobs. Route `/federation` in the "2. Model" group. Backend additive field:
  import records now include `schema_sha256` (computed from `feature_names`/`dtypes`) so the
  table can show it; pinned in `tests/api/test_federation_imports.py`. No browser encryption.
- **F6.5** `benchmarks/p9_federation.py` → `benchmarks/p9_federation.json` +
  `benchmarks/p9_federation.md` (Markdown regenerated from the JSON): aggregation time by
  strategy, DP overhead, compile/keygen/predict cost for the aggregated mean linear model,
  two independent clients on one served tree circuit, key-load share, and refused
  configurations recorded as failed rows with their error.
- **F6.6** tier accounting and suite totals (below).

**Measured (this host, 2026-12-23; `benchmarks/p9_federation.json`).**

| Quantity | Value |
| :--- | ---: |
| aggregation `mean` / `sample_weighted` / `forest_union` (2 linear/tree parties) | 0.098 / 0.068 / 0.272 ms |
| aggregation `mean` + DP (ε=1, δ=1e-5, clip=1) | 0.446 ms (overhead 0.348 ms, 4.55×) |
| DP block | sensitivity 1.0, σ=3.7306, achieved ε=1.0, δ(σ)≤δ: true |
| refused rows | 3 (`forest_union`+DP, `mean` over tree cards, `sample_weighted` without weights), all `AggregationError` |
| compiled aggregated linear model | compile 0.0497 s, keygen 0.000339 s, simulate 2 rows 0.0401 s, execute 1 row 0.0043 s, 0 PBS / 11-bit accumulator, labels agree |
| served tree bundle | compile 0.4470 s, register 0.0296 s, 36 PBS; 4,853 / 946 / 6,837 / 3,261 B |
| two independent clients keygen / evaluation key | 0.450 and 0.556 s; 37,731,224 B each |
| per-row encrypt (a / b) | 54.1–70.7 ms / 57.2–69.9 ms |
| per-row HTTP round trip (a / b, first → cached) | 1,243.1 → 128.2 ms / 268.4 → 143.2 ms |
| per-row decrypt (a / b) | 1.13–1.16 ms / 1.13–1.20 ms |
| labels vs simulation | both clients true |
| `EvaluationKeys.deserialize` median | 48.4 ms |
| direct `HEModelServer.run` first (miss) vs cached | 342.8 ms vs 217.0 ms (ratio 0.633) |

**F6.4 tests.** `webui/src/api/federation.test.ts` (5) and
`webui/src/pages/Federation.test.tsx` (5): upload multipart part, list/detail/aggregate body
pass-through, empty state, imports table + validation error, DP form body + inline warning,
sample-weighted weights and `forest_union`+DP block, provenance inspection + DP badge,
compile hand-off + status + links. Vitest 76 / 12 files → **86 / 14 files**; `npm run build`
and `npm run lint` clean (zero warnings).

**F6.6 totals.** Fast tier **506** tests, Tier-2 **17** tests, **523** collected; Vitest
**86** tests / 14 files; `ruff check .` clean; `sphinx -b html -W --keep-going` succeeded.

## Encrypted threshold aggregation with OpenFHE (CKKS/BFV)

The plaintext federation path (`FederatedAggregator`, the HTTP API and the Web UI) remains
the coordinator-trust default. For deployments that cannot give the aggregator plaintext
weights, `hesurrogate/federation/encrypted.py` wires the federation round to
`OpenFHEBackend` (`[openfhe]` extra):

1. **Setup** — `EncryptedFederationSession.create` runs OpenFHE multiparty DKG; every silo
   keeps its secret share (`save_party_share`, 0600 JSON) and the aggregator receives only
   the public context (`EncryptedFederationAggregator`).
2. **Local fit / upload** — silos fit locally, export a `ModelCard`, and upload an
   `EncryptedContribution` JSON envelope. Linear/GLM and `torch_state` cards send encrypted
   flattened parameters (`flatten_model_card`, chunked by `batch_size`); tree/XGBoost cards
   send encrypted out-of-fold predictions (`encrypt_predictions`, soft vote).
3. **Encrypted aggregation** — parameter contributions are scaled and summed
   homomorphically (`homomorphic_scale` + `homomorphic_add`, depth-0/1); prediction
   contributions are averaged the same way. The layout gate rejects mismatched feature
   schemas, shapes, dtypes, classes or task/architecture before any crypto call.
4. **Collective decryption** — each silo produces a `decryption_share`; the aggregator fuses
   the full set into the plaintext vector and reconstructs the global `ModelCard` +
   estimator (`decrypt_aggregated_parameters`). No DP noise is added on this path.

Measured 2026-12-27 on the dev host (`benchmarks/g43_encrypted_federation.py`, snapshot
`benchmarks/g43_encrypted_federation.json`), 3 silos, OpenFHE 1.6.2.0.22.4, CKKS batch size
16 depth 1: DKG 0.0177 s; encrypt 5 parameters 3.6 ms; weighted aggregation 9.6 ms; 3
decryption shares 33.3 ms; fusion + reconstruction 36.2 ms; public context 351,693 B;
aggregate envelope 351,798 B; max abs coefficient error vs plaintext 1.80e-5; accuracy
encrypted/plaintext 0.9917/0.9917 (label agreement 1.0); tree prediction max abs error
2.93e-5, tree accuracy 0.9000/0.9000 (label agreement 0.9833). Zero DP accuracy
degradation (no DP noise applied).

Known gaps: the encrypted path is a core-library flow only (no control-plane HTTP route or
Web UI toggle yet); OpenFHE Python bindings expose full-threshold decryption so every
participating silo share is required (no t-of-n subset); the tree path returns the averaged
prediction vector rather than a portable tree bundle; BFV accepts integer data only.

## Deliberate non-goals

- No training on encrypted data, no DP-SGD, no local DP, no secure aggregation, no threshold or
  multi-key FHE.
- No encrypted cross-party linkage or PSI; no cross-task/cohort federation.
- No server-side ensembling or fusion of separately compiled circuits.
- No `pickle`/`joblib` on the import path; no encryption in a browser.
- No change to the serving contract: `/predict-fhe` plaintext JSON stays 415.

## Honest gaps

- F0–F6 are implemented. The Web UI Federation page is covered by Vitest component tests
  and the backend routes by `tests/api/test_federation_*.py`; there is no Playwright/E2E
  spec for `/federation` yet (the cohort pages have the same gap).
- The `.hepayloads` container is a transport artifact (there is no server endpoint that
  ingests the archive itself yet); the CLI `predict` command encrypts CSV rows on the fly.
  `fetch-specs` requires an archive member set limited to the four client-specs files.
- Aggregated `torch_state` cards exist in the core but cannot compile through the API draft
  yet (`card_to_fhe_estimator` supports linear/tree only).
- DP covers one released averaged parameter vector only; repeated releases need the
  operator to track composition (no accountant across aggregations in v1).
- Brevitas adapters cannot be persisted (`UpdateStateDictImpl` in Brevitas 0.10.2), so
  `torch_state` cards cover plain modules / state dicts only for now.
- DP over trees, repeated releases and training are out of scope; the F3 mechanism protects one
  released averaged parameter vector only.
- The evaluation-key cache is per server instance and is bounded in serialized bytes; it is
  dropped on model swap and never persisted, so a process restart re-parses each key once.
