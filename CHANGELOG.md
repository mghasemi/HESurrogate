# Changelog

All notable changes to HESurrogate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added — Encrypted federated aggregation over OpenFHE (G4.3)

- `hesurrogate/federation/encrypted.py` (re-exported from `hesurrogate.federation`):
  - `EncryptedFederationSession.create(party_ids, scheme=, batch_size=, multiplicative_depth=)`
    runs OpenFHE DKG; each silo keeps a `party_material` secret share (0600 JSON via
    `save_party_share` / `load_party_share`) and the aggregator receives only
    `export_public_context()`.
  - `EncryptedContribution` / `EncryptedAggregate` JSON envelopes (base64 ciphertexts +
    public metadata; no secret bytes) with strict schema validation and
    `EncryptedFederationAggregator` (public context only, no secret shares).
  - Parameter path for linear/GLM and `torch_state` neural cards: deterministic
    `flatten_model_card` / `reconstruct_model_card`, chunked CKKS/BFV encryption
    (`encrypt_parameters`/`encrypt_model_parameters`), encrypted weighted average via
    `homomorphic_scale` + `homomorphic_add` (`aggregate_parameters`), full-threshold
    decryption shares (`decryption_share`) fused with `combine_decryption_shares` /
    `decrypt_aggregated_parameters`, rebuilding a validated `ModelCard` + estimator.
  - Prediction path for tree ensembles / XGBoost: `encrypt_predictions` →
    `aggregate_predictions` → `decrypt_aggregated_predictions` returns the encrypted
    weighted-averaged soft-vote predictions.
  - Schema gate over feature names/dtypes/shapes/classes/task/architecture; weights
    normalized and validated; `bfv` requires integer values.
  - No DP noise: encrypted aggregation recovers the plaintext weighted average up to
    CKKS approximation error (measured max abs coefficient error 1.8e-5).
- Tests: `tests/federation/test_encrypted_aggregate.py` — 10 fast (codec, envelopes,
  weights/layout/refusal matrix, share files, import boundary) + 3 `fhe_execute`
  (3-silo CKKS linear aggregation matching plaintext on labels/accuracy, 3-silo tree
  encrypted prediction averaging, 2-silo torch_state parameter aggregation). Measured
  snapshot/benchmark `benchmarks/g43_encrypted_federation.py` → `.json` + `.md`:
  3-silo DKG 0.0177 s, encrypt 3.6 ms, aggregate 9.6 ms, collective decrypt 36.2 ms,
  encrypted/plaintext accuracy both 0.9917 (label agreement 1.0), tree accuracy both
  0.9000 (max abs probability error 2.9e-5), zero DP accuracy degradation.
- Docs: encrypted aggregation section + measured table in
  `docs/guides/multi-client.md`; API reference entry; CHANGELOG/AGENTS updated.
  Encrypted path is a core SDK flow (not yet on the HTTP API/Web UI); OpenFHE
  full-threshold requires every silo share (no t-of-n subset); tree path releases
  averaged predictions, not a portable tree bundle. Suite: 575 fast / 26 gating Tier-2 +
  2 experimental / 603 collected / 86 Vitest.

### Added — OpenFHE threshold CKKS/BFV backend (G4.2)

- `hesurrogate/backends/openfhe.py`: `OpenFHEBackend` (`name="openfhe"`,
  formats `CKKS`/`BFV`, optional extra `openfhe`): sequential OpenFHE multiparty DKG
  (`dkg_session`, `generate_key_material` lead/session convenience,
  `dkg_party_materials`), shared global public context export
  (`export_public_context`; CryptoContext + joined PublicKey envelope), public/secret
  key-material JSON serialization, homomorphic addition and plaintext-scalar
  multiplication (CKKS real, BFV exact integer), and full-threshold collective
  decryption (`threshold_decrypt_share` lead/main + `combine_decryption_shares`); batch
  encryption/decryption for single-party keys. Capabilities advertise threshold, DKG,
  homomorphic add/scale and encrypted aggregation; model circuit compilation and
  re-encryption remain `BackendNotSupportedError`.
- Registry now registers `openfhe`; `CryptoBackend.optional_extra` and the
  availability error name the `hesurrogate[openfhe]` extra. Missing dependency raises a
  clear `BackendError` naming the extra; importing `hesurrogate.backends` still imports
  neither `openfhe`, `concrete` nor `torch`.
- Dependencies/docs: `openfhe>=1.6.2,<1.7` in `[openfhe]` and
  `requirements-extras.txt` (lock path `openfhe==1.6.2.0.22.4` for CPython 3.11);
  `KeyPolicy` validates OpenFHE backend/format/scheme compatibility; guide
  `docs/guides/backends.md` gains the OpenFHE section, capability matrix and measured
  table.
- Tests: `tests/backends/test_openfhe_backend.py` — 4 fast (registry/capabilities,
  policy/constructor, key-material schema, unsupported ops/dependency error) + 3
  `fhe_execute` (3-party CKKS weighted aggregation + collective decryption + reload,
  BFV exact integer aggregation + type guards, CKKS single-key round-trip). Suite:
  565 fast / 23 gating Tier-2 + 2 experimental / 590 collected / 86 Vitest.

### Added — Cryptographic backend abstraction and key policy (G4.1)

- **Backend interface** (`hesurrogate/backends/`): `CryptoBackend` ABC with
  `BackendCapabilities`, `KeyRequest`, `KeyMaterial`, `CompileRequest`,
  `CompiledCircuit`, `CiphertextBatch`, `BackendError`/`BackendNotSupportedError`/
  `KeyMaterialError`; optional threshold/DKG/re-encryption/homomorphic methods default to
  `BackendNotSupportedError`. Backend registry `get_backend` /
  `HESURROGATE_CRYPTO_BACKEND` / `register_backend` / `available_backends`.
- **`KeyPolicy`** (`hesurrogate/backends/policy.py`): pooled backend/ciphertext-format,
  threshold/participant and serving key-limit fields (`ttl_seconds`, `max_key_bytes`,
  `max_total_bytes`, `max_keys`, `max_input_bytes`); `validate_backend` and
  `check_key_request` fail early with `KeyPolicyError` or `BackendNotSupportedError`.
  `hesurrogate.runtime.server.hybrid.KeyPolicy` now re-exports the same class.
- **`ConcreteMLBackend`** (`hesurrogate/backends/concrete_ml.py`): single-key TFHE
  implementation covering key generation (client keystore integration), public key
  material serialization/deserialization, circuit compilation/load/save via
  `.hebundle`, encrypted evaluation and decryption; advertises threshold, DKG,
  homomorphic add/scale, re-encryption and encrypted aggregation as unsupported.
  The serving client/server and bundle export now route Concrete primitives through
  this backend; `import hesurrogate.backends`, `.runtime.client` and `.runtime.server`
  still import neither `concrete` nor `torch`.
- **Tests/docs**: `tests/backends/test_crypto_backends.py` — 11 fast tests (registry,
  capabilities, policy, key-material schema, circuit compile/save/load, unsupported
  operations, import boundary) + 1 `fhe_execute` end-to-end backend round-trip
  (keygen → public serialize/deserialize → encrypt → evaluate → decrypt matches
  `fhe="simulate"`); new user guide `docs/guides/backends.md`, API reference entries,
  Google-style docstrings. Suite: 561 fast / 20 gating Tier-2 + 2 experimental /
  583 collected / 86 Vitest.

### Added — Honest FHE Benchmark (protocol v1.0.1 + measured results, G2.1–G2.2)

- `benchmarks/DESIGN.md` — frozen pre-registered protocol v1.0.1 (`protocol_sha256`
  `9d8c55eb…036d1`; v1.0.1 pre-measurement clarification: one 5-trial search chain per
  model family, pooled to the 20-trial budget): 8 offline tabular datasets (4
  classification, 4 regression), two equal-budget arms (plaintext AutoML → post-hoc
  quantisation/compilation vs simulation-scored `FHESurrogateSearch`), sealed splits,
  simulation-vs-execution divergence, Pareto-frontier definitions and a descriptive
  statistical plan.
- `benchmarks/honest_benchmark.py` — single-command reproducibility and measurement:
  `--protocol`, `--check`, `--run` (also `benchmarks/honest_benchmark_run.py`),
  with pinned dataset/split fingerprints and environment pins; pinned by
  `tests/test_honest_benchmark_protocol.py`.
- Measured snapshot `benchmarks/honest_benchmark.json` + `benchmarks/honest_benchmark.md`
  and the published docs page [`docs/guides/honest-benchmark.md`](docs/guides/honest-benchmark.md):
  mean paired Δ −0.0275 (W/T/L 3/0/5, bootstrap 95 % CI [−0.0606, +0.0024], 0 failures)
  — no evidence of
  HESurrogate superiority under the frozen protocol; frontier counts, encrypted round-trip
  costs and simulation-vs-execution divergence (one 1.0055 absolute / 0.0012 relative
  regression gap on `friedman2`) are reported, with the budget-overrun finding on
  `friedman2` (baseline 442-PBS tree beat the budget-constrained HESurrogate).
- Reproducible archive builder `benchmarks/archive_honest_benchmark.py` (`stage` /
  `verify` / `publish` / `attach`) and Zenodo dataset record
  [10.5281/zenodo.25669296](https://doi.org/10.5281/zenodo.25669296) (raw results,
  protocol, reports, scripts, environment manifest, deterministic tarballs, SHA256SUMS);
  `benchmarks/honest_benchmark_archive.json` records the verified deposit and the DOI is
  cited on the docs page.

### Added — Client-side production hardening (G3.1)

- **Client calibration metadata** (`hesurrogate/core/split.py`, `hesurrogate/bundle/he_bundle.py`):
  `SplitFHEPipeline.compile` records `calibration_profile_` from the calibration inputset
  and `HEModelBundle` persists it inside `preprocessor.joblib` →
  `schema["calibration_profile"]` (both `client` raw and `transformed` scopes: per-feature
  `min`/`max`, quantile sketch `p05`–`p95`, PSI decile `psi_edges` and
  `psi_reference_proportions`, `n_rows`, `inputset_fingerprint`). No new bundle file; the
  frozen bundle layout/contract is unchanged, and `load_he_bundle` restores the profile.
- **Opt-in pre-encryption guardrails** (`hesurrogate/runtime/client/client.py` +
  `guardrails.py`): `HEModelClient(..., input_guard="off"|"warn"|"reject")` (default
  `"off"`). `"warn"` emits `PreEncryptionWarning` with a JSON-safe `.report`; `"reject"`
  raises `InputRangeError` before any ciphertext is produced. `input_range_report(X)` is a
  pure diagnostic; a missing profile warns and skips validation. Reports include scope,
  feature index/name, `below_min`/`above_max`, bounds, observed range, row count/indices.
- **Client-side PSI drift hooks**: `HEModelClient(..., on_drift=callable,
  drift_threshold=0.25)` computes per-feature PSI against calibration decile bins before
  encryption and calls the hook (failures recorded in `drift_hook_failures`, never
  breaking inference); `drift_report(X)` is the explicit local diagnostic. `health()` now
  reports `input_guard`, `drift_hook` and a `calibration_profile` summary. `on_request`
  context carries `input_guard`/`drift` when present.
- **Client CLI** (`hesurrogate/federation/cli.py`): `hesurrogate-client encrypt|predict`
  accept `--input-guard`, `--drift-threshold` and `--drift-log FILE.jsonl` (appends local
  PSI reports as JSON lines; nothing is sent to the server).
- **Tests/docs**: `tests/runtime/test_client_guardrails.py` (8 fast tests), one Tier-2
  encrypted guardrail test in `tests/runtime/test_client.py`, 2 fast CLI tests; new
  sections in `docs/guides/serving.md` and `docs/guides/bundles-and-registry.md`.
  Suite: 541 fast / 17 gating Tier-2 + 2 experimental / 560 collected / 86 Vitest; ruff
  and Sphinx `-W` clean.

### Added — Encrypted client key storage and keygen seed policy (G3.2)

- **Envelope-encrypted local keys** (`hesurrogate/runtime/client/key_storage.py`,
  `hesurrogate/runtime/client/client.py`): `HEModelClient(key_storage="encrypted")`
  (default) packs Concrete ML's plaintext keyset into a single AES-256-GCM blob
  (`keys.enc`) under a random per-keystore DEK, wrapped with a KEK; plaintext
  `keystore.json` holds only non-secret metadata (key-set id, file digests, KDF params,
  public evaluation-key digest). KEK precedence: `kek_provider=` callable (KMS/keyring) →
  `kek=` raw 32-byte key → `key_passphrase=` (scrypt) → `HESURROGATE_KEY_KEK` →
  `HESURROGATE_KEY_KEK_FILE` (0600). Plaintext keys exist only in an ephemeral 0700 temp
  dir while Concrete loads them into memory, then are deleted; tamper/wrong-KEK/
  mismatched-evaluation-key-digest refusals raise `KeyStorageError`. `key_storage="plaintext"`
  is a dev-only opt-out; dev clients migrate legacy plaintext keysets into the envelope;
  production (`HESURROGATE_MODE=prod` / `HESURROGATE_ENV=production`) refuses plaintext
  storage, legacy plaintext keysets, local-dev KEKs and test-seeded keystores.
- **Keygen seed policy**: `generate_keys(secret_seed=..., encryption_seed=...)` now uses
  fresh 128-bit OS entropy by default (Concrete's bare default seed path is not used);
  caller-provided fixed seeds raise `KeygenSeedError` outside a test environment
  (`HESURROGATE_MODE=test` or pytest; production always denies), and seeds are stored only
  inside the encrypted blob (never metadata/health/logs). `health()["key_storage"]`
  reports mode/environment/backend/encryption state/`kek_source`/key-set id.
- **CLI/packaging**: `hesurrogate-client keygen --key-storage encrypted|plaintext`
  (default encrypted; JSON records the choice); `cryptography>=41` declared explicitly
  (already pinned transitively at 51.0.1). Docs: `serving.md` (storage/KEK/modes/seed
  policy), `multi-client.md`, `deployment.md`, API index entries for guardrails/key_storage.
- **Tests**: `tests/runtime/test_client_key_storage.py` (8 fast + 2 `fhe_execute`),
  1 CLI keygen test; existing encrypted client/API/multiclient tests pass unchanged.
  Suite: 550 fast / 19 gating Tier-2 + 2 experimental / 571 collected / 86 Vitest; ruff
  and Sphinx `-W` clean.

## [0.1.0] — 2026-12-26

First public release of the **library** on PyPI and the `linux/amd64` runtime image on
Docker Hub (`mghasemi/hesurrogate`).

### Added

- `hesurrogate.core`: `SplitFHEPipeline` (the client/server FHE boundary), FHE search spaces
  with structural forbidden rules, simulation-scored cross-validation (`fhe="simulate"`),
  `FHESurrogateSearch` and `FHEAML`/`EOA` search, circuit profiling and `FHEObjective`
  budgets.
- `hesurrogate.adapters`: catalogue of compile-able Concrete ML estimators with a structural
  FHE contract, plus PyTorch/Brevitas QAT and ONNX adapters and the TFHE-rs radix gate.
- `hesurrogate.compiler`: calibration, compilation, `DebugArtifacts` capture and the
  release gate comparing plaintext / simulated / encrypted decisions.
- `hesurrogate.bundle`: `.hebundle` schema-v2 packaging (`preprocessor.joblib`,
  `quantized_model.joblib`, `client.zip`, `server.zip`, checksummed manifest),
  architecture-aware `HEModelRegistry`, recompilation hook and optional MLflow export.
- `hesurrogate.explain`: simulation-backed permutation importance, PDP/ALE, SALib
  sensitivity (Sobol/Morris/δ), conformal intervals, fidelity reports and Markdown/JSON/
  LaTeX/PDF/ZIP reports.
- `hesurrogate.runtime`: client cryptographic SDK, server FHE runtime, hybrid multi-segment
  runtime and typed key policy.
- `hesurrogate.federation`: restricted `.modelcard` interchange (no pickle), plaintext
  aggregation (`mean`/`sample_weighted`/`forest_union`) with optional one-shot Gaussian DP,
  client CLI (`hesurrogate-client`) and `.hepayloads` batch containers.
- `hesurrogate_mcp`: MCP tools over the HTTP control plane.
- Repository-host applications (not packaged in the wheel): FastAPI control/serving plane
  (`api/`) and React/Vite Web UI (`webui/`).
- Documentation at <https://hesurrogate.readthedocs.io/en/latest/> and a `linux/amd64`
  Docker image (`mghasemi/hesurrogate`, `docker/Dockerfile`).

### Frozen contracts

- `.hebundle` schema-v2 layout, `ARTIFACT_ROLES` and `configuration.bundle_format_version == 1`
  are frozen for 0.1.x and pinned by `tests/bundle/test_contract_v010.py`.

### Experimental (quarantined) gates

- The Rust crate build gate and the TFHE-rs radix gate are marked `experimental`
  (pytest marker `experimental`, CLI `python benchmarks/interop_gate.py`); release-gating
  CI excludes them so upstream TFHE-rs version skew or a missing Rust toolchain cannot
  fail a release. See [`docs/guides/interoperability.md`](docs/guides/interoperability.md).

### Known limitations

- `linux/arm64` wheels/images are blocked upstream (`concrete-python` publishes no Linux
  aarch64 wheel).
- TFHE-rs radix ciphertext interoperability is blocked upstream (TFHE-rs version skew) and
  rejected by a version-expressed gate.
- Server-side live drift monitoring, encrypted general retraining, heterogeneous stacking
  and recursive encrypted forecasting are excluded by design (client-side SDK hooks cover
  monitoring).

[0.1.0]: https://github.com/mghasemi/HESurrogate/releases/tag/v0.1.0
