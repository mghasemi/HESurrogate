# Rust export and TFHE-rs interoperability

HESurrogate can package a compiled circuit for a Rust consumer, and it defines when
TFHE-rs radix ciphertext interoperability is available. On the pinned stack
(`concrete-python==2.10.0`), the Rust export works and TFHE-rs is **refused** because
execution returns wrong labels or aborts the process.

## Rust export

`concrete-python` serialises a compiled server either as a native shared library
(`.so`, bound to one architecture) or as **MLIR** plus the compilation configuration.
`fhe_circuit.server.save(path, via_mlir=True)` writes the latter — `circuit.mlir`,
`configuration.json`, `client.specs.json`, `composition_rules.json`, `is_simulated`,
`versions.json` — which the `concrete_macro::from_concrete_python_export_zip!` macro can
unpack, recompile the MLIR at build time and generate Rust client/server stubs.

Concrete ML's `FHEModelDev.save()` already defaults to `via_mlir=True`, so every
`.hebundle` written by HESurrogate already carries a Rust-importable `server.zip`.
HESurrogate can additionally generate a Rust crate around it:

```python
from hesurrogate.bundle import HEModelBundle, save_he_bundle, verify_he_bundle

bundle = HEModelBundle(pipeline=pipeline, task_name="toy", stage=stage_result)
path = save_he_bundle(bundle, "build/toy.hebundle", rust_export=True)
verify_he_bundle(path)          # checks the crate digests too
```

`save(..., rust_export=True)` writes `<bundle>/rust/` containing `Cargo.toml`,
`src/main.rs`, `README.md` and `rust_export.json`, and records per-file SHA-256 in
`configuration.fhe.rust_export`.

Making your own crate (outside a bundle) from a `server.zip`:

```python
from hesurrogate.bundle.rust_export import (
    export_rust_crate, mlir_export_summary, verify_rust_export,
)

summary = mlir_export_summary("build/toy.hebundle/server.zip")
crate_dir = export_rust_crate("build/toy.hebundle/server.zip", "build/toy-rust")
verify_rust_export("build/toy.hebundle/server.zip", crate_dir)
```

- `mlir_export_summary` proves the zip is an MLIR export and lifts the function name,
  abstract input/output shapes and encodings from `client.specs.json`; a native `.so`
  zip is refused with an actionable `via_mlir` explanation.
- The generated crate is deterministic: no timestamps, sorted keys, so regenerating it
  from the same `server.zip` gives the same bytes.
- The generated `main.rs` contains keygen and one client/server stub pair per function,
  with the input tensor built from the artifact's abstract shape.

### Reference measurements

4-bit depth-3 tree bundle:

| Artifact | Bytes |
| :--- | ---: |
| `server.zip` (MLIR export) | 3,303 |
| … of which `circuit.mlir` uncompressed | 5,020 |
| `rust/` crate total | 10,256 |
| `Cargo.toml` / `src/main.rs` / `README.md` / `rust_export.json` | 366 / 1,680 / 1,851 / 1,056 |

`rust_export=True` adds 0.028 s at save time; verification adds 0.0002 s. The export
describes one function (`_lambda__proxy`), input shape `[1, 8]` at integer width 6, output
`[1, 3, 1]` at width 4.

### Notes and limitations

- **The crate is generated, never built here.** No Rust toolchain is on the generating
  host and `crates.io` is unreachable through its proxy; the crate's `README.md` and the
  manifest's `known_gaps` say so. The first `cargo build` is the real gate.
- Identifier naming is unverified against `concrete-macro`'s beta API; the artifact's
  function name is used verbatim.
- The crate pins `concrete = "=2.10.1-rc1"`, the version paired with `concrete-python`
  2.10 in Concrete's manual; availability of that exact crate version is unverified here.
- No Rust-vs-simulation comparison exists (needs a working crate and two keygens).

## TFHE-rs ciphertext interoperability

`concrete.fhe.tfhers` exists in `concrete-python` 2.10.0 and concrete-ml 1.9.0 exposes
`ciphertext_format="tfhe-rs"` for 8-bit `DecisionTreeClassifier` /
`RandomForestClassifier` / `XGBClassifier`. **Compilation works; execution does not** on the
pinned stack:

| Measurement (depth-3, 8-feature, 3-class tree; 200 rows) | Concrete format | TFHE-rs radix format |
| :--- | ---: | ---: |
| `compile()` wall time | 0.49 s | 1.34 s |
| programmable bootstraps | 78 | 137 |
| `circuit.size_of_inputs` | 192 B | 768 B |
| `circuit.size_of_outputs` | 49,176 B | 196,704 B |
| `predict(fhe="simulate")` | works | `ValueError: Simulation with TFHE-rs ciphertext inputs/outputs is not yet implemented` |
| `predict(fhe="execute")` vs plaintext | — | **wrong labels, 3 of 5 disagree** |

At the deployment boundary:

| Measurement | Result |
| :--- | :--- |
| `FHEModelClient.get_serialized_evaluation_keys(include_tfhers_key=True)` | returns a large TFHE-rs key, or **aborts** with `malloc(): corrupted top size` in `_concretelang` |
| `FHEModelServer(path)` | `_tfhers_bridge is None` (concrete-ml 1.9.0 sets it to `None` in `__init__`) |
| `tfhers.bridge.import_value(<radix ct>)` | panic `the size limit has been reached`, interpreter aborted (SIGABRT, shell exit 134) |

**Root cause (measured).** The compiled circuit's input LWE dimension is **2048** (GLWE
polynomial 1024), while `concrete_ml_extensions.get_crypto_params_radix()` describes a
**834**-dimension / polynomial-2048 / `pbs_base_log=23` keyset:

```text
compiled keyset   lweSecretKeys: [{lweDimension: 2048}, …],
                  lweBootstrapKeys: [{levelCount: 1, baseLog: 23, glweDimension: 2, polynomialSize: 1024}]
radix params      lwe_dimension: 834, polynomial_size: 2048, pbs_base_log: 23, pbs_level: 1
```

A ciphertext produced with the second cannot fit the buffer the first allocates. Concrete's
manual scopes TFHE-rs ciphertext interoperability to **Concrete v2.11+**, which this pin
(`concrete-ml==1.9.0` → `concrete-python==2.10.0`) cannot move to.

### What the library enforces

`hesurrogate.adapters.tfhers` gates the format:

- **Structural check first.** Only 8-bit `DecisionTree` / `RandomForest` / `XGBClassifier`
  pass; a `LogisticRegression` or a 6-bit tree is rejected with the estimator and bit width
  named. Unknown formats are refused.
- **Version refusal.** `tfhe_rs_status(estimator)` compares the installed `concrete-python`
  against `TFHERS_MIN_CONCRETE_VERSION = "2.11"` and returns the reason. The refusal lifts
  automatically when the pin moves.
- **Escape hatch.** `SplitFHEPipeline.compile(..., allow_unmeasured_tfhe_rs=True)` bypasses
  only the **stack** refusal, never an invalid request. It compiles a circuit whose only
  execution path aborts.
- **No bundling.** `HEModelBundle.save` refuses a TFHE-rs circuit.
- **Pinned failure.** `tests/compiler/test_tfhers_upstream_block.py` runs a probe in a
  subprocess and asserts the abort text, so a future fix surfaces as a failing test rather
  than silent breakage.

### Limitations

- TFHE-rs support is blocked upstream; re-measure when `concrete-python` reaches 2.11+.
- No shared-secret-key flows are implemented (both Concrete-initiated and TFHE-rs-initiated
  key exchange need the import path that aborts).
- No conversion-latency telemetry: the conversion loop is what aborts. Only structural costs
  (`size_of_inputs`/`size_of_outputs`, PBS count) are recorded.
