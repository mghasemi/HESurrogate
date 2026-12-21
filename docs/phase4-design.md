# Phase 4 — split packaging, provenance and the architecture gate

Implementation design for `hesurrogate_implementation_plan.md` §2 Phase 4 (P4.1–P4.4).
Status: **landed.** Code: `hesurrogate/bundle/{he_bundle,registry,mlflow_adapter}.py`;
tests: `tests/bundle/test_he_bundle.py` (15 fast).

## The layout, and the one artifact §4.1 did not list

```
<name>.hebundle/
├── preprocessor.joblib        fitted client_preprocessor + input feature schema
├── quantized_model.joblib     the terminal estimator's fitted state
├── client.zip                 client.specs.json + serialized_processing.json
├── server.zip                 compiled circuit (linux/amd64 here)
└── <name>.hebundle.manifest.json
```

`quantized_model.joblib` is an addition. §4.4 asks for "an automated re-compilation hook
from the saved quantized model + calibration fingerprint" — that hook needs a saved
quantised model, and neither of the other three artifacts is one. A compiled
`concrete.fhe.Circuit` cannot be pickled (measured: `ValueError: ctypes objects containing
pointers cannot be pickled`), and `server.zip` is lowered machine code.

What goes in it is the estimator's `__dict__` minus the live circuit
(`fhe_circuit_`, `_is_compiled`), serialised with **cloudpickle** — a new declared
dependency. Plain `pickle` refuses concrete-ml's tree models outright: their ONNX→numpy
inference is a local lambda (`_tree_inference`), and pickle cannot serialise lambdas by
name. Measured after a round trip (depth-3 tree, logistic regression): plaintext predictions
identical, and the recompiled circuit reproduces the original's simulated predictions
exactly. Size: 6.5 KB for the tree, 2.1 KB for the linear model; the whole bundle is 21 KB.

The manifest lives **inside** the directory, unlike SKSurrogate's sidecar-beside-the-file.
A directory bundle has to be self-contained: moving it must move its checksums, or the first
consumer action loses verification. Filename lookup tolerates a rename (a bundle copied to
`restored.hebundle/` still carries `toy.hebundle.manifest.json`), and a directory with two
manifests is refused as ambiguous.

## Manifest content (schema v2, no schema bump)

The manifest is SKSurrogate's v2 record; FHE provenance goes in `configuration["fhe"]`, which
v2 already treats as free-form:

| key | value |
| :--- | :--- |
| `engine`, `concrete_ml_version`, `concrete_python_version` | measured from the environment |
| `estimator`, `estimator_step`, `estimator_params`, `n_bits`, `bit_width_params` | from the estimator itself |
| `compile_params` | the keyword arguments `compile()` actually received |
| `max_integer_bit_width`, `programmable_bootstrap_count`, `key_switch_count`, `complexity`, `op_counts` | Phase 2.4 profile of the compiled circuit |
| `calibration.fingerprint`, `calibration.n_rows`, `calibration.bounds`, `calibration.reference` | Phase 3.1 report |
| `verification` | Phase 3.3 report (or `null`), plus `stage_passed` |
| `target` | `os`, `arch`, `device`, `python`, `concrete_python` |
| `ciphertext_format` | `"concrete"` today; `"tfhe-rs"` is Phase 7 |

Each of the four artifacts carries an independent SHA-256 and byte size in
`artifacts[]`. `verify_he_bundle()` re-hashes every one **and** recomputes the manifest's own
`manifest_digest`, so a tampered artifact, a tampered manifest and a truncated bundle are all
refused (`HEBundleIntegrityError`) rather than half-loaded.

Honest gaps are written into `known_gaps` at save time, not left for a reader to infer:

* `server.zip` is compiled for a named `os`/`arch`/`device` and is not portable;
* the verification gate did not run → "simulate-vs-execute agreement is unmeasured";
* the gate ran simulation-only → "no encrypted execution was run for this bundle".

## Promotion is blocked, not warned (P4.4)

`HEModelRegistry.promote()` compares the version's recorded target with the current host on
`os`, `arch` and `device`. A mismatch raises `ArchitectureMismatchError`, and the state is
left untouched — a refused promotion must not half-apply. Measured behaviour:

```
recorded {'os': 'linux', 'arch': 'arm64', ...}   current {'os': 'linux', 'arch': 'x86_64', ...}
promote(..., "staging")                      → ArchitectureMismatchError (state still candidate)
promote(..., "staging", X_calibration=Xtr)   → new version registered + promoted, history
                                               records action="recompile"
promote(..., "archived", allow_cross_architecture=True)
                                             → record moves; the recorded target still
                                               says arm64 (the circuit did not)
```

The recompilation path is `load → HEModelBundle.recompile(X_calibration) → register`, which
runs Phase 3.1 calibration and Phase 3.2 compilation on the saved quantised model. The
calibration inputset is the caller's: it is the one piece of information a bundle cannot
carry, because it is data.

## MLflow adapter (P4.3)

`export_mlflow_he()` logs the four artifacts plus the manifest and an `mlflow.json`
descriptor (`flavor: "hesurrogate.split-fhe"`). It deliberately does not pretend to produce
an `MLmodel`: two payloads that must not be confused are not one model. The descriptor
builder is pure and tested; the logging path needs MLflow, which is **not installed on this
host**, so that path is unexercised here and the missing-package error names the extra
(`hesurrogate[mlflow]`) as AGENTS.md requires.

## Measured bundle (toy depth-3 tree, 40 training rows, 3 features)

| quantity | value |
| :--- | ---: |
| bundle directory | 21 170 bytes over 5 files |
| `quantized_model.joblib` | 6 480 bytes (cloudpickle state) |
| circuit | 6-bit max integer width, 36 programmable bootstraps |
| manifest | 4 artifact checksums + recalibration provenance |
| verify → load → recompile | plaintext equal, simulated equal |
