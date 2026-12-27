# Multi-client federation — operator and client walkthrough

This guide is the end-to-end walkthrough of the federation flow (phases F0–F6): **parties
train locally and export `.modelcard` archives → the coordinator imports and aggregates them
(optionally with one-shot Gaussian DP) → compiles a draft into a normal FHE bundle → gates and
promotes it → each client fetches the client-only specs, generates its own key pair, uploads
only its public evaluation key, encrypts rows, calls `/predict-fhe` and decrypts locally.**

Boundary in one sentence: **the control plane's default aggregation is plaintext (a trust
boundary), while encrypted serving is ciphertext-only — the private key and plaintext
features never leave the client, and nothing is encrypted in a browser.** A threshold
**encrypted aggregation** path built on OpenFHE CKKS/BFV (DKG, encrypted weighted average,
collective decryption) is available in the core library — see
[Encrypted aggregation with OpenFHE](#encrypted-aggregation-with-openfhe-threshold-ckksbfv).

## End-to-end walkthrough

Prerequisites: a task with a target and at least two partitions (`train` for aggregation
context/data, `calibration` for circuit calibration, and ideally `test` for gates); the API
running with `uvicorn api.main:create_app --factory --port 8013`; a coordinator API key in
`HESURROGATE_API_KEY` when auth is enforced (or a session cookie via the Web UI).

### 1. Party: train locally and export a model card

Each party trains on its own plaintext rows and exports a **restricted model card**: a ZIP of
`modelcard.json` + `arrays.npz` + `manifest.json` (no pickle, no joblib; `np.load` with
`allow_pickle=False`). Supported families are `linear` (`LogisticRegression`/`LinearRegression`
coef/intercept), `tree` (`DecisionTree*`/`RandomForest*`) and plain `torch_state`
(`torch.nn.Sequential`); Brevitas modules are refused.

```python
from sklearn.linear_model import LogisticRegression
from hesurrogate.federation import export_model_card, save_model_card

model = LogisticRegression(max_iter=500).fit(X_party, y_party)
card = export_model_card(
    model,
    feature_names=["f0", "f1", "f2", "f3"],   # ordered; every party must match
    dtypes=["float64"] * 4,                   # every party must match
    party_id="party-a",
    preprocessor_sha256=shared_digest,        # optional declaration when a preprocessor exists
)
save_model_card("party-a.modelcard", card)
```

Every party must agree on the ordered feature schema (`feature_names` + `dtypes`) and, when
using a shared preprocessor, on its SHA-256. The coordinator resolves the preprocessor policy
(`identity`, `fit` from a coordinator partition, or `supplied` from a registered bundle) and
checks every card's declaration.

### 2. Coordinator: import cards

Upload each archive with a multipart part named `file`:

```bash
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" \
  -F "file=@party-a.modelcard" \
  http://localhost:8013/api/federation/toy/imports

curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" \
  -F "file=@party-b.modelcard" \
  http://localhost:8013/api/federation/toy/imports
```

The upload validates the archive before storing it and returns metadata including `import_id`,
`party_id`, `family`, `bytes`, `schema_sha256`, `preprocessor_sha256` and the array
descriptors. Invalid archives answer **422** with the failing member/field in `detail`; a task
at `HESURROGATE_MAX_IMPORTS_PER_TASK` (default 32) answers **409**. Each task stores imports
newest-first; the Web UI Federation page (`/federation`) shows the same table, upload form and
validation errors without encrypting anything in the browser.

### 3. Coordinator: aggregate (with or without DP)

`POST /api/federation/{task}/aggregate` runs in a spawned child process (Concrete tracing
needs the main thread) and writes an immutable draft under
`federation/<task>/aggregations/<aggregation_id>/` containing `federation.json`,
`aggregated.modelcard` and `preprocessor.joblib`.

```bash
# Plain mean of linear parties
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/federation/toy/aggregate \
  -d '{
        "strategy": "mean",
        "import_ids": ["<import-a>", "<import-b>"],
        "preprocessor": {"kind": "identity"},
        "n_bits": 4,
        "partition": "train"
      }'

# Sample-weighted average
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/federation/toy/aggregate \
  -d '{
        "strategy": "sample_weighted",
        "weights": {"party-a": 1.0, "party-b": 3.0},
        "preprocessor": {"kind": "identity"},
        "n_bits": 4
      }'

# Tree parties: union into one random forest (no DP)
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/federation/toy/aggregate \
  -d '{"strategy": "forest_union", "preprocessor": {"kind": "identity"}, "n_bits": 4}'

# Linear parties with one-shot Gaussian DP on the released parameters
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/federation/toy/aggregate \
  -d '{
        "strategy": "mean",
        "preprocessor": {"kind": "identity"},
        "dp": {"enabled": true, "epsilon": 1.0, "delta": 1e-5, "clip_norm": 1.0},
        "n_bits": 4
      }'
```

- `strategy`: `mean` (average linear/torch_state parameters), `sample_weighted` (weights keyed
  by `party_id`, normalised to sum to 1), or `forest_union` (union of tree cards).
- `import_ids` omitted uses every stored import of the task; fewer than two selected imports
  is **409** (with DP enabled, one party is **422** `X-Reason: dp-single-party`).
- `preprocessor`: `identity` (parties already emit the model input space), `fit` (fit
  `StandardScaler`/`MinMaxScaler` once on the coordinator partition named by `partition`), or
  `supplied` (reuse the `preprocessor.joblib` digest of the registered bundle named by
  `source_version`). Never upload a joblib file: the policy is coordinator-owned.
- `partition`: coordinator partition used for tracing and counting rows (default `train`).
- The response carries `aggregation_id`, `strategy`, ordered `parties` (with `weight` when
  weighted), `schema_sha256`, `preprocessor_sha256`, `preprocessor_policy`, `dp` (the full DP
  block or the explicit string `"none"`), `n_bits`, `aggregated_model` and the full
  `federation` block. Re-aggregating creates a **new** id; an earlier draft is immutable.
- `GET /api/federation/{task}/aggregations` lists summaries newest-first;
  `GET .../aggregations/{id}` returns the full `federation.json` document plus `files`.

These HTTP routes implement the plaintext coordinator aggregation (with optional one-shot
Gaussian DP). The threshold-encrypted alternative lives in
`hesurrogate.federation.encrypted` and is described in the next section.

### 4. Coordinator: compile the draft into a bundle

The draft is compiled by the existing bundle compile route, not a second endpoint:

```bash
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/bundles/toy/v1/compile \
  -d '{
        "federation_aggregation": "<aggregation_id>",
        "partition": "train",
        "calibration_partition": "calibration",
        "n_verify_samples": 3
      }'
# -> 202 {"job_id": "...", "status": "queued", "version": "v1", ...}
```

Poll `GET /api/bundles/toy/compile/{job_id}` (or the Jobs page / WebSocket stream). The job
re-runs the normal calibration → compile → verify stage and registers the bundle; the manifest
carries the aggregation provenance as `configuration.federation` (including the `dp` block or
`"none"`). An unknown `aggregation_id` is **404** before any job is created. The Web UI
Federation page exposes the same hand-off: inspect a draft, keep or edit the new version name
and partitions, click **Compile draft**, and follow the compile status with links to Model
Bundles and Jobs.

### 5. Coordinator: gates and promotion

```bash
# Quality gates (five verdicts: bundle_integrity, bit_width, fidelity, predictive, encrypted_sanity)
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/gates/toy/v1/evaluate \
  -d '{"partition": "test", "min_accuracy": 0.7, "require_encrypted_sanity": true}'

# Promote after the gate passes (approvers/required_approvals are optional policy)
curl -sS -H "X-API-Key: $HESURROGATE_API_KEY" -H "Content-Type: application/json" \
  -X POST http://localhost:8013/api/registry/toy/v1/promote \
  -d '{"state": "production", "approvers": ["alice", "bob"], "required_approvals": 2}'
```

A failed gate is a `200` with `passed: false` and the failing gate named; an architecture
mismatch refuses promotion (a circuit compiled for another `os`/`arch`/`device` is blocked, not
warned). Promotion assigns the `production` alias; `/api/models/{task}/production/...` then
resolves the bundle for clients.

### 6. Each client: fetch specs, keygen, upload key, encrypt, predict, decrypt

```bash
# 1. Download and unpack the client-only archive (client.zip, preprocessor.joblib, manifest.json, README.txt).
hesurrogate-client fetch-specs --api http://localhost:8013 --task toy --ref production \
    --out /tmp/he-client-specs

# 2. Generate the key pair locally (private + evaluation keys). --force regenerates.
hesurrogate-client keygen --specs /tmp/he-client-specs

# 3. Upload ONLY the public evaluation key; record its key_uid binding.
hesurrogate-client upload-key --api http://localhost:8013 --task toy --ref production \
    --specs /tmp/he-client-specs --key-uid-out /tmp/key-uid.json

# 4. Encrypt a CSV dataset into a ciphertext-only .hepayloads archive.
hesurrogate-client encrypt --specs /tmp/he-client-specs --csv rows.csv \
    --out rows.hepayloads

# 5. Encrypt, POST ciphertexts to /predict-fhe, decrypt locally, write a CSV.
hesurrogate-client predict --api http://localhost:8013 --task toy --ref production \
    --specs /tmp/he-client-specs --csv rows.csv --out out.csv \
    --key-uid <uid> --proba

# 6. Local bundle/schema health without touching key material.
hesurrogate-client status --specs /tmp/he-client-specs
```

Example transcript shape (abridged, pretty-printing omitted; field names match the CLI;
values are host-specific):

```text
$ hesurrogate-client status --specs /tmp/he-client-specs
{"specs_dir": "/tmp/he-client-specs", "schema_sha256": "...", "task_name": "toy",
 "model_version": "v1", "task": "classifier", "classes": [0, 1], "n_features": 4,
 "feature_names": ["f0", "f1", "f2", "f3"], "client_specs_sha256": "...",
 "has_keys": true, "mode": "client"}
$ hesurrogate-client upload-key --api http://localhost:8013 --task toy --ref production \
    --specs /tmp/he-client-specs --key-uid-out /tmp/key-uid.json
{"key_uid": "...", "model_version": "v1", "bytes": 37731224,
 "key_uid_out": "/tmp/key-uid.json"}
```

The actual CLI prints indented JSON; the full binding record (`key_uid`, `task`, `ref`,
`model_version`, `key_set_id`, `bytes`, `sha256`, `created_at`) is written to `--key-uid-out`.
`--key-uid` sends a stored key reference; without it
the CLI sends inline `evaluation_keys` as a multipart part. `--chunk-size` controls rows per
encrypted request (default `max_rows`); `--proba` is classifier-only and adds one
`proba_<class>` column per class next to the label. Two independent clients each run `keygen`
separately, upload their own key, and both can call `/predict-fhe` against the same compiled
circuit with their own `key_uid`.

| Command | What leaves the machine | Output |
| :--- | :--- | :--- |
| `fetch-specs` | a `GET` to `/api/models/{task}/{ref}/client-specs` | unpacked specs directory |
| `keygen` | nothing (local key generation) | key directory + key-set id |
| `upload-key` | `evaluation_keys()` only (`application/octet-stream`) | `key_uid` printed and recorded in `--key-uid-out` |
| `encrypt` | nothing (local) | `.hepayloads` archive |
| `predict` | serialized ciphertexts (+ `key_uid` or inline evaluation keys) | CSV with `prediction` (and `proba_<class>` with `--proba`) |
| `status` | nothing (reads manifest/preprocessor only) | JSON health + schema hash |

`--force` on `keygen` invalidates older ciphertexts' decryptability — it is opt-in.

Client keys are stored in an AES-256-GCM envelope keystore by default (keys live outside
the bundle; never upload the private key). In production (`HESURROGATE_MODE=prod`), set
`HESURROGATE_KEY_KEK` or `HESURROGATE_KEY_KEK_FILE` (0600) — or supply `kek_provider=` /
`key_passphrase=` through the SDK — and plaintext key storage is refused. See
{doc}`serving` for the envelope format, KEK precedence and keygen-seed policy.

`fetch-specs` refuses unknown archive members (including traversal names such as `../evil`) and
missing `client.zip`/`preprocessor.joblib`/`manifest.json`, and it refuses to overwrite a
non-empty `--out` directory. `upload-key` refuses to run before `keygen` and never reads or
prints the private key. `predict` refuses `--proba` on regressors before any request is sent.
The CLI never prints API keys, private keys or feature values; it prints only metadata JSON.

## Encrypted aggregation with OpenFHE (threshold CKKS/BFV)

`hesurrogate.federation.encrypted` runs the federation round with no plaintext model weights
or predictions at the aggregator. It uses the `OpenFHEBackend` threshold backend
(`pip install 'hesurrogate[openfhe]'`; linux x86_64 manylinux_2_34 wheel on CPython 3.11).
See also the [crypto backends guide](backends).

```python
from hesurrogate.adapters import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.federation import (
    EncryptedFederationAggregator, EncryptedFederationSession,
    decrypt_aggregated_parameters, export_model_card,
)

party_ids = ["silo-a", "silo-b", "silo-c"]
# 1. Setup: one DKG run; each silo keeps its own secret share.
session = EncryptedFederationSession.create(
    party_ids, scheme="CKKS", batch_size=16, multiplicative_depth=1
)
# The aggregator receives only the public context (never party shares):
aggregator = EncryptedFederationAggregator(
    session.backend, session.export_public_context()
)

# 2. Each silo trains locally and exports a ModelCard; only weights are encrypted.
def local_card_for(party, X, y):
    pipeline = SplitFHEPipeline(
        [("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=300))]
    ).fit(X, y)
    return export_model_card(
        pipeline.fhe_estimator,
        feature_names=["f0", "f1", "f2", "f3"],
        dtypes=["float64"] * 4,
        party_id=party,
    )

cards = {party: local_card_for(party, X_party[party], y_party[party]) for party in party_ids}
contributions = [
    session.encrypt_parameters(party, card).to_bytes()
    for party, card in cards.items()
]

# 3. Aggregator computes the encrypted weighted average (depth 0/1).
aggregate = aggregator.aggregate_parameters(
    contributions, weights={"silo-a": 1.0, "silo-b": 2.0, "silo-c": 3.0}
)

# 4. Every silo produces a partial decryption; the quorum fuses shares.
shares = [session.decryption_share(party, aggregate) for party in party_ids]
result = decrypt_aggregated_parameters(
    session.backend,
    aggregate,
    {party: session.party_material(party) for party in party_ids},
)
global_card, global_estimator = result.card, result.estimator
```

For tree ensembles / XGBoost, local models have no averageable parameter vector; the
encrypted payload is the silo's **out-of-fold prediction vector** (here
`local_probabilities[party]` is a local model's `predict_proba` output on shared rows):

```python
contributions = [
    session.encrypt_predictions(
        party, local_probabilities[party], model_family="DecisionTreeClassifier"
    )
    for party in party_ids
]
aggregate = aggregator.aggregate_predictions(
    contributions, weights={"silo-a": 2.0, "silo-b": 1.0, "silo-c": 1.0}
)
averaged_predictions = session.decrypt_predictions(aggregate)
```

Key properties:

- **DKG / shares** — OpenFHE multiparty key generation creates one shared public key; each
  silo keeps a 0600 JSON share (`save_party_share` / `load_party_share`) and the aggregator
  holds only the public context (`EncryptedFederationAggregator` has no party shares). Public
  key material and contribution/aggregate envelopes contain no secret bytes.
- **Encrypted uploads** — `EncryptedContribution` and `EncryptedAggregate` are JSON envelopes
  (base64 ciphertexts + public metadata). Parameter layouts must match across silos
  (feature schema, shapes, dtypes, classes, task/architecture); predictions must match in
  shape. Local plaintext data never crosses the boundary.
- **Homomorphic weighted average** — depth-0 `EvalAdd` plus one plaintext-scalar
  multiplication per contribution (`homomorphic_scale`); CKKS accepts real parameters, BFV
  is exact-integer only.
- **Full-threshold collective decryption** — OpenFHE's Python bindings require every party
  share; `threshold = participants`, and combining fewer shares raises
  `EncryptedAggregationError`. No DP noise is added on this path: the encrypted aggregate
  is the exact weighted average up to CKKS approximation error.

Measured on the development host with the 3-silo demo
(`env -u PYTHONPATH ./.venv/bin/python benchmarks/g43_encrypted_federation.py`,
snapshot `benchmarks/g43_encrypted_federation.json`):

| Measurement | Value |
| :--- | :---: |
| 3-silo DKG key generation | 0.018 s |
| 3 local HESurrogate logistic fits | 1.04 s |
| encrypt one 5-parameter vector | 3.6 ms |
| homomorphic weighted aggregation | 9.6 ms |
| 3 decryption shares | 33.3 ms |
| collective decrypt + reconstruct | 36.2 ms |
| plaintext weighted aggregation (reference) | 0.14 ms |
| public context / aggregate envelope | 351,693 B / 351,798 B |
| max abs coefficient error vs plaintext | 1.8 × 10⁻⁵ |
| accuracy (encrypted / plaintext) | 0.9917 / 0.9917 |
| tree prediction max abs error | 2.9 × 10⁻⁵ |
| tree accuracy (encrypted / plaintext) | 0.9000 / 0.9000 |

These are real encrypted OpenFHE executions (no simulation). **Limitations:** the encrypted
path is a core-library SDK flow and is not yet exposed on the control-plane HTTP API or Web
UI; full-threshold decryption requires all participating silos (no t-of-n subset); the tree
path decrypts the averaged prediction vector (soft vote) rather than reconstructing a
portable tree bundle; and BFV supports integers only.

## DP parameter guide and guarantees (F3)

| Parameter | Meaning | Rules / defaults |
| :--- | :--- | :--- |
| `epsilon` (ε) | privacy-loss budget of the Gaussian mechanism on the released parameters | required when `dp.enabled`; finite and **> 0**; larger ε = weaker privacy |
| `delta` (δ) | failure probability of the ε-DP guarantee | default `1e-5`; must satisfy `0 < delta < min(0.1, 1 / n_parties)` |
| `clip_norm` (C) | joint L2 clipping norm applied to each party's flattened parameter vector before averaging | default `1.0`; finite and **> 0** |
| `seed` | deterministic noise seed for tests/reproducibility; production uses OS entropy | optional int |

Calibration: each party's parameter arrays are flattened in sorted key order and jointly
clipped to L2 norm `C`; the weighted mean has sensitivity `Δ = 2 C max_i w_i` (uniform
`2C/n`); noise `N(0, σ²)` is added per coordinate with `σ` calibrated so
`δ(ε, σ, Δ) ≤ delta`. The response's `dp` block records `mechanism: "gaussian"`,
`accountant: "analytic-gaussian"`, `sensitivity`, `sigma`, `n_parties`, `max_weight`,
`clipped_parties`, `seed`, and `check: {delta, achieved_epsilon, delta_le_requested}`. Example
measured values: ε=1, δ=1e-5, clip=1, two equal parties → sensitivity 1.0, `σ=3.7306`,
achieved ε=1.0.

**Guarantees.** This protects the **released averaged parameter vector** against inference
about an individual party's contribution under a **single** release of the aggregation
output.

**Non-guarantees.** It is **not** per-row local DP, **not** DP-SGD, **not** DP trees, and
**not** secure aggregation: the coordinator still sees every party's model state in plaintext;
local training and a party's own model are outside the guarantee; repeated aggregations are
separate releases with **no composition accounting** in v1; `forest_union` + DP is refused
(no DP tree mechanism). DP therefore cannot be offered when the threat is the coordinator
itself — that requires secure aggregation, which is a deliberate non-goal.

## Shared vs independent keys

| Aspect | Independent keys (default) | Shared-key mode |
| :--- | :--- | :--- |
| Setup | each client runs `generate_keys()` in its own key directory | deliberately copy one client's key directory (e.g. `specs.client-keys`) to other parties |
| Trust domain | one per client; a ciphertext can only be decrypted by its key holder | all holders collapse into **one trust domain**; any holder can decrypt any ciphertext it obtains |
| Private key storage | stays only on that client | present on every holder's machine |
| Server storage | only each client's public evaluation key (`key_uid` per user/key) | same public evaluation keys; server cannot tell which holder sent a request |
| Revocation | revoke one `key_uid`; other clients unaffected | rotating the shared key invalidates all holders' ciphertexts at once |
| Appropriate use | separate parties / clients, the default | only parties that already trust each other (e.g. one operator's two devices) |

`key_set_id` is derived from the circuit and is identical for independent clients — compare
`evaluation_keys()` **bytes** when checking distinctness, never the directory name.

## Failure modes and refusals

| Status | Where | Meaning / fix |
| :--- | :--- | :--- |
| `422` (`invalid-modelcard`) | `POST /api/federation/{task}/imports` | archive failed validation (bad schema, missing/extra member, hash/shape mismatch, pickle refused); `detail` names the field/member |
| `409` | imports upload | task reached `HESURROGATE_MAX_IMPORTS_PER_TASK`; delete an import or raise the cap |
| `409` | `.../aggregate` | fewer than two stored imports selected, or a non-DP single party |
| `422` (`dp-single-party`) | `.../aggregate` | DP-enabled aggregation selected fewer than two parties |
| `422` | `.../aggregate` | schema mismatch between cards, unsupported family/strategy combination, missing/invalid weights, invalid DP parameters, `forest_union` + DP, or coordinator preprocessor/schema conflict |
| `404` | imports/aggregations/compile | unknown `import_id`, `aggregation_id`, or `federation_aggregation` handed to compile |
| `403` | `/predict-fhe`, `GET/DELETE /api/keys/{uid}` | `key_uid` belongs to another (non-admin) user; admins may inspect/evaluate any uid but `/api/keys` still lists only their own |
| `409` | `/predict-fhe` | `key_uid` is bound to a different model version, or both a `key_uid` and an inline key were supplied |
| `413` | key upload / uploads | evaluation key exceeds `HESURROGATE_MAX_EVAL_KEY_MB` (512 MiB default), or model card exceeds `HESURROGATE_MAX_MODELCARD_MB` (64 MiB default) |
| `415` | `/predict-fhe` | JSON body instead of multipart ciphertexts (plaintext JSON remains refused) |
| `400` | `/predict-fhe` | garbage ciphertext (Concrete cannot deserialize) or malformed multipart |
| `422` (`unexpected-key-part`) | `POST /api/keys/{task}/{ref}` | multipart upload carried a part other than `evaluation_keys`/`file`/`key`, e.g. `secret_key`; never upload a private key |
| `422` (`missing-key-part`) | `POST /api/keys/{task}/{ref}` | multipart upload had zero or more than one key part |

The upload/key routes accept only public evaluation keys; the SDK/CLI have no private-key
upload path. The raw `application/octet-stream` key form stores opaque bytes (it cannot
validate the key format; Concrete rejects garbage at execution).

## Evaluation-key cache on the server (F5.3)

`HEModelServer` deserializes a client's serialized evaluation keys once and keeps the parsed
key object in a bounded in-memory LRU keyed by SHA-256 of the serialized bytes. The cap is
`HESURROGATE_EVAL_KEY_CACHE_MB` MiB (default **256**, `0` disables the cache and restores the
old per-payload deserialization). Accounting is by serialized-key bytes; a key larger than the
whole cap is parsed for the request and not retained. The cache is dropped when a bundle is
replaced (model swap) and is never logged or written to disk; the runtime exposes only metadata
counters (`entries`, `bytes`, `hits`, `misses`, `skips`, `evictions`, limits). With two
independent clients on one circuit the server can hold both keys at once (bounded by the cap);
each key is parsed once per cache lifetime, not once per row.

## `.hepayloads` container format

A `.hepayloads` file is a ZIP of **ciphertexts plus metadata only**:

| Member | Content |
| :--- | :--- |
| `request.json` | `schema_version` (`"1"`), `schema_sha256`, `key_set_id`, `row_count`, `created_at`, `task_name`, `model_version` |
| `row-000000.bin`, `row-000001.bin`, … | one serialized ciphertext per row, in row order |

There is no plaintext member (no CSV, `.npy`, pickle or preprocessor): the reader
accepts exactly `request.json` + `row-NNNNNN.bin` names and refuses any extra member,
duplicate name, directory entry, encrypted member, empty payload, missing/extra row,
malformed/extra metadata field, or a corrupt/truncated archive (ZIP CRC and
central-directory checks). The declared uncompressed size is capped at 1 GiB.

`schema_sha256` is the SHA-256 of the canonical client schema
(`task`, `classes`, `n_features`, `feature_names`). `HEModelClient.load_hepayloads`
also refuses an archive whose schema hash, task name, model version or key-set id does
not match the loaded client, so payloads cannot be silently decrypted under another
circuit or private key.

## SDK batch helpers

All in `hesurrogate.runtime.client.HEModelClient` (client-side, plaintext in /
ciphertexts out / decrypted locally):

- `encrypt_rows(X) -> list[bytes]` — per-row ciphertexts; inputs larger than `max_rows`
  are processed in chunks of at most `max_rows` rows.
- `predict_batch(X, send, chunk_size=None, proba=False) -> np.ndarray` — encrypt, send
  and decrypt in streamed chunks (default stride `max_rows`; `chunk_size` must not exceed
  it). Returns labels, probabilities (`proba=True`) or regression values.
- `write_hepayloads(X, path, created_at=None) -> dict` — encrypt and write a
  `.hepayloads` archive atomically; returns the recorded metadata plus `path`.
- `load_hepayloads(path) -> list[bytes]` — validate the archive and bind it to this
  client's schema/version/key set.
- `read_hepayloads(path) -> (meta, payloads)` — structural reader with no client
  needed (same allow-list and integrity checks).

## Roles, authentication and key ownership (F5.1)

- **Serving routes need an authenticated caller, not a task share.** With auth enforced
  (`HESURROGATE_REQUIRE_AUTH=1` or a shared key configured), `GET /api/models/{task}/{ref}/client-specs`,
  `POST /api/keys/{task}/{ref}` and `POST /api/inference/{task}/{ref}/predict-fhe` accept any
  authenticated user/key: a client registers its own evaluation key and uses only its own
  `key_uid`. Task sharing roles (`viewer` / `editor` / `owner`) gate the **control plane**
  (datasets, experiments, compile, bundles, registry, federation imports/aggregations), not
  the serving endpoints.
- **A key_uid belongs to one user on one (task, resolved version).** Another non-admin user
  gets **403** on `/predict-fhe`, `GET /api/keys/{uid}` and `DELETE /api/keys/{uid}`; a key
  bound to a different model version gets **409**; supplying a `key_uid` and an inline
  evaluation key together is **409**; an unknown uid is **404**; an oversized key **413**.
- **Admins.** `GET /api/keys` always lists only the caller's own keys (the admin's list does
  not enumerate other users' keys); an admin can `GET`/`DELETE` any key by `key_uid` and is
  allowed to evaluate with a `key_uid` owned by another user (the route's ownership check
  bypasses for admins). Admin status is not required for normal client inference.

## Shared-key mode is an explicit trade-off (F5.2)

Independent keys are the default: each party runs `keygen` and holds its own private key;
a ciphertext encrypted under one key can only be decrypted by that holder, and the server
stores only public evaluation keys. **Shared-key mode** means deliberately copying a key
directory (for example `specs.client-keys`) between parties so several clients encrypt and
decrypt with the same circuit/private key. That collapses all holders into **one trust
domain**: any holder can decrypt any ciphertext it obtains, and the server cannot tell which
holder sent which request. Only copy a key directory when the parties already trust each
other; never treat shared keys as isolation.

Never upload a secret key. The SDK/CLI have no method that returns the private key for
upload (`upload-key` sends only `evaluation_keys()`), and the key-upload route accepts a
single multipart part named `evaluation_keys` (or `file`/`key`): any extra multipart part —
for example `secret_key` — is refused with **422** and `X-Reason: unexpected-key-part`, and
two key parts are refused with `422` `missing-key-part`. The raw
`application/octet-stream` upload form stores opaque public evaluation-key bytes; it cannot
inspect the key format (Concrete rejects garbage at execution instead), so the refusal is a
workflow guard, not cryptographic validation.

## Security and failure notes

- Never upload a secret key: the API accepts only evaluation keys on `/api/keys`.
- Copying a key directory between parties collapses them into one trust domain (any
  holder can decrypt any ciphertext it obtains); independent keys are the default. See
  shared-key mode above and never upload a secret key (the upload route refuses extra
  multipart parts such as `secret_key` with 422 `unexpected-key-part`).
- Common refusals: `403` (key owned by another user), `409` (key bound to a different
  model version, or key_uid + inline key both supplied), `413` (request/key too large),
  `415` (JSON body instead of multipart ciphertexts), `422` (impossible request),
  `400` (garbage ciphertext or malformed multipart).
- The server never receives plaintext features; encrypt with the CLI or SDK on the
  client, never in a browser.
- The coordinator sees plaintext model cards and aggregation inputs; DP at the aggregation
  release point is the only privacy mechanism on that side and has the scope stated above.

See {doc}`../federation-design` §F4–§F6 for implementation decisions and measured numbers,
and {doc}`../api/index` for the module reference
(`hesurrogate.federation.cli`, `hesurrogate.runtime.client`).
