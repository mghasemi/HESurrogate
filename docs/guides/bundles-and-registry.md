# Bundles and the model registry

A **bundle** packages a fitted split pipeline, its compiled circuit, and full provenance so
it can be verified, moved, recompiled and promoted safely.

## Bundle layout

```
<name>.hebundle/
├── preprocessor.joblib        fitted client_preprocessor + input feature schema + calibration profile
├── quantized_model.joblib     the terminal estimator's fitted state (cloudpickle)
├── client.zip                 client.specs.json + serialized_processing.json
├── server.zip                 compiled circuit (linux/amd64)
└── <name>.hebundle.manifest.json
```

The manifest lives **inside** the directory so the bundle is self-contained — moving it
moves its checksums. Filename lookup tolerates a rename (a bundle copied to
`restored.hebundle/` still carries `toy.hebundle.manifest.json`); a directory with two
manifests is refused as ambiguous.

Why `quantized_model.joblib` exists: the recompilation hook needs a saved quantised model.
A compiled `concrete.fhe.Circuit` cannot be pickled (ctypes objects), and `server.zip` is
lowered machine code. The file stores the estimator's `__dict__` minus the live circuit
(`fhe_circuit_`, `_is_compiled`), serialised with **cloudpickle** — plain `pickle` refuses
Concrete ML's tree models because their ONNX→numpy inference is a local lambda
(`_tree_inference`). After a round trip, plaintext predictions are identical and the
recompiled circuit reproduces the original's simulated predictions.

## Saving, loading and verifying

```python
from hesurrogate.bundle import HEModelBundle, load_he_bundle, save_he_bundle

bundle = HEModelBundle(pipeline=pipeline, task_name="toy", stage=stage_result)
save_he_bundle(bundle, "build/toy.hebundle")

loaded = load_he_bundle("build/toy.hebundle")   # checksums verified, circuit not loaded
```

Each artifact carries an independent SHA-256 and byte size in `artifacts[]`.
`verify_he_bundle()` re-hashes every artifact **and** recomputes the manifest digest, so a
tampered artifact, a tampered manifest and a truncated bundle are all refused
(`HEBundleIntegrityError`) rather than half-loaded. The SDK uses
`verify_he_bundle(..., allow_missing=...)` for a **client-only** extraction (client.zip +
preprocessor + manifest + README): every present file is checksum-checked and the manifest
digest must still match.

### Client calibration profile

`preprocessor.joblib` stores `{"preprocessor": ..., "schema": ...}`. The schema now also
carries `calibration_profile` (written by `SplitFHEPipeline.compile` from the calibration
inputset and persisted through the bundle; recompilation refreshes it from the new
`X_calibration`). It contains, for both `client` (raw) and `transformed` scopes:

- `min` / `max` per feature;
- a quantile sketch (`quantiles`: `p05`/`p25`/`p50`/`p75`/`p95`);
- PSI reference bins (`psi_edges`, `psi_reference_proportions`);
- `profile_version`, `n_rows`, `inputset_fingerprint` and bin conventions.

The client SDK reads this metadata locally to warn/reject out-of-calibration inputs before
encryption and to compute PSI drift reports ({doc}`serving`). It lives inside
`preprocessor.joblib`, so the bundle's file list and manifest contract are unchanged;
bundles written without it simply report `calibration_profile: null` and the guard skips
validation with a warning.

### Manifest content

The manifest is SKSurrogate's schema v2 record; FHE provenance goes in
`configuration["fhe"]`:

| Key | Value |
| :--- | :--- |
| `engine`, `concrete_ml_version`, `concrete_python_version` | environment versions |
| `estimator`, `estimator_step`, `estimator_params`, `n_bits`, `bit_width_params` | from the estimator |
| `compile_params` | keyword arguments `compile()` actually received |
| `max_integer_bit_width`, `programmable_bootstrap_count`, `key_switch_count`, `complexity`, `op_counts` | profile of the compiled circuit |
| `calibration.fingerprint`, `calibration.n_rows`, `calibration.bounds`, `calibration.reference` | calibration report |
| `verification` | verification report (or `null`), plus `stage_passed` |
| `target` | `os`, `arch`, `device`, `python`, `concrete_python` |
| `ciphertext_format` | `"concrete"` (or `"tfhe-rs"`, refused at save time) |
| `rust_export` | per-file SHA-256 of the crate when `rust_export=True` (experimental gate — see {doc}`interoperability`) |
| `federation` | federation provenance and optional DP block when the bundle comes from an aggregation |

Honest gaps are written into `known_gaps` at save time, for example:

- `server.zip` is compiled for a named `os`/`arch`/`device` and is not portable;
- the verification gate did not run → "simulate-vs-execute agreement is unmeasured";
- the gate ran simulation-only → "no encrypted execution was run for this bundle".

## Recompilation

```python
new_bundle = loaded.recompile(X_calibration)
```

`recompile` runs calibration and compilation on the saved quantised model. The calibration
inputset is yours to supply: it is the one piece of information a bundle cannot carry,
because it is data.

## Registry and architecture gate

```python
from hesurrogate.bundle import HEModelRegistry

registry = HEModelRegistry(root="var/registry")
registry.register(bundle)
registry.promote(task_name, version, "staging", X_calibration=X_train)
```

`HEModelRegistry.promote()` compares the version's recorded target with the current host on
`os`, `arch` and `device`. A mismatch raises `ArchitectureMismatchError` and leaves the state
untouched — a refused promotion never half-applies. To move across architectures, pass
`X_calibration=` to trigger the recompile path
(`load → HEModelBundle.recompile(X_calibration) → register`); the history records
`action="recompile"`. `allow_cross_architecture=True` moves the record without recompiling,
and the recorded target still says the old architecture because the circuit did not change.

Reference behaviour on a saved `arm64` record promoted on an `x86_64` host:

```
promote(..., "staging")                      → ArchitectureMismatchError (state still candidate)
promote(..., "staging", X_calibration=Xtr)   → new version registered + promoted (action="recompile")
promote(..., "archived", allow_cross_architecture=True)
                                             → record moves; recorded target still says arm64
```

## Frozen contract (v0.1.0)

As of `hesurrogate 0.1.0` the split-bundle contract below is frozen for 0.1.x. It is pinned
by `tests/bundle/test_contract_v010.py`: changing a value is a contract change and requires a
bundle-format or release version bump in the same commit.

| Element | Frozen value |
| :--- | :--- |
| package version | `0.1.0` |
| directory contents | `preprocessor.joblib`, `quantized_model.joblib`, `client.zip`, `server.zip`, `<name>.hebundle.manifest.json` (plus optional `rust/` when `rust_export=True`) |
| `ARTIFACT_ROLES` | `preprocessor.joblib` → `client-preprocessor+feature-schema`; `quantized_model.joblib` → `server-estimator-state (re-compilation source)`; `client.zip` → `client-cryptographic-and-quantisation-specs`; `server.zip` → `server-compiled-circuit` |
| manifest `schema_version` | `2` (SKSurrogate schema v2) |
| `configuration.bundle_format_version` | `1` (`BUNDLE_FORMAT_VERSION`) |
| `configuration.fhe.ciphertext_format` | `"concrete"` (TFHE-rs is refused at save time) |
| `configuration.fhe.target` | exactly `os`, `arch`, `device`, `python`, `concrete_python` |
| `artifacts[]` entry | exactly `path`, `role` (matches `ARTIFACT_ROLES[path]`), `sha256` (64 hex), `bytes` |
| manifest digest | `manifest_digest` at the top level; `verify_he_bundle` recomputes it |
| client/server boundary | `preprocessor.joblib` + `client.zip` client-side; `server.zip` server-side; `quantized_model.joblib` development/re-compilation only (never sent to the server) |
| verification | fail-closed: any byte/size/manifest mismatch raises `HEBundleIntegrityError` |

## MLflow adapter

`export_mlflow_he()` (in `hesurrogate.bundle.mlflow_adapter`, optional extra `hesurrogate[mlflow]`)
logs the artifacts, the manifest and an `mlflow.json` descriptor
(`flavor: "hesurrogate.split-fhe"`). It deliberately does **not** produce an `MLmodel`:
a split FHE bundle is two payloads (client preprocessor and server circuit) that must not
be confused as one model.

## Reference measurements

Toy bundle (depth-3 tree, 40 training rows, 3 features):

| Quantity | Value |
| :--- | ---: |
| bundle directory | 21 170 B over 5 files |
| `quantized_model.joblib` | 6 480 B (cloudpickle state) |
| circuit | 6-bit max integer width, 36 programmable bootstraps |
| verify → load → recompile | plaintext equal, simulated equal |

## Limitations

- The server circuit is **not portable** across `os`/`arch`; recompile on the target.
- The MLflow logging path requires the optional MLflow package and is not always installed;
  a missing package raises an error naming the `hesurrogate[mlflow]` extra.
- `HEModelRegistry` gates a single `server.zip`; hybrid bundles (see {doc}`hybrid-models`)
  are not promoted through it.
- Brevitas QAT adapters cannot currently be persisted in a bundle: their trained module
  trips Brevitas 0.10.2's `UpdateStateDictImpl` enum. The recompilation hook covers
  scikit-learn estimators only.
