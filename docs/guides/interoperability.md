# Rust export and TFHE-rs interoperability

> **Status: experimental (non-gating for releases).** Both interop gates here — the Rust
> crate build gate and the TFHE-rs radix gate — are marked `experimental`: their tests carry
> the `experimental` pytest marker, release-gating CI excludes them
> (`pytest -m "not experimental"`), and upstream blockers never fail a release. Inspect the
> status with `python benchmarks/interop_gate.py` (JSON: `gate: "interop"`,
> `status: "experimental"`, `release_gating: false`). The nightly workflow runs them in a
> separate `experimental-interop` job with `continue-on-error: true`.

HESurrogate can package a compiled circuit for a Rust consumer, and it defines when
TFHE-rs radix ciphertext interoperability is available. On the pinned stack
(`concrete-python==2.10.0`), the generated Rust crate builds and executes (measured below)
and TFHE-rs is **refused** because execution returns wrong, nondeterministic labels or
aborts the process — including under `concrete-python==2.11.0` (measured 2026-12-25).

## Rust export (experimental)

The Rust export gate is **experimental**: `save(..., rust_export=True)` and the crate
generator are deterministic and tested on small circuits, but building the generated crate
is an opt-in gate (`tests/bundle/test_rust_export_build.py`, marked `experimental`, skipped
when `cargo` is absent).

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
`build.rs`, `src/main.rs`, `README.md`, `rust_export.json` and the crate-local
`server.zip` copy, and records per-file SHA-256 in `configuration.fhe.rust_export`.

Making your own crate (outside a bundle) from a `server.zip`:

```python
from hesurrogate.bundle.rust_export import (
    export_rust_crate, mlir_export_summary, verify_rust_export,
)

summary = mlir_export_summary("build/toy.hebundle/server.zip")
crate_dir = export_rust_crate("build/toy.hebundle/server.zip", "build/toy-rust")
verify_rust_export(crate_dir)
```

- `mlir_export_summary` proves the zip is an MLIR export and lifts the function name,
  abstract input/output shapes, encodings and `rawInfo` integer type (`integer_precision`,
  `signed`) from `client.specs.json`; a native `.so` zip is refused with an actionable
  `via_mlir` explanation.
- The generated crate is deterministic: no timestamps, sorted keys, so regenerating it
  from the same `server.zip` gives the same bytes.
- The generated `main.rs` contains keygen and one client/server call pair per function,
  with input tensors built from the artifact's abstract shape and element types
  `concrete-macro` generates from `rawInfo` (a single input/output is a bare value, two or
  more a tuple).
- The crate-local `server.zip` differs from the bundle's artifact in one member:
  `composition_rules.json` `null` → `[]` (see below). Both digests are recorded
  (`source_server_zip_sha256`, `server_zip_sha256`).

### Reference measurements

4-bit depth-3 tree bundle (`benchmarks/p7_interop.py` → `benchmarks/p7_interop.json`):

| Artifact | Bytes |
| :--- | ---: |
| bundle `server.zip` (MLIR export) | 3,303 |
| … of which `circuit.mlir` uncompressed | 5,020 |
| crate `server.zip` copy | 3,301 |
| `Cargo.toml` / `build.rs` / `src/main.rs` / `README.md` / `rust_export.json` | 705 / 927 / 1,648 / 3,158 / 1,721 |

`rust_export=True` adds 0.029 s at save time; verification adds 0.0004 s. The export
describes one function (`_lambda__proxy`), input shape `[1, 8]` at integer width 6 and
`rawInfo` precision 64, output `[1, 3, 1]` at width 4.

### Building and running the crate (measured 2026-12-25)

`benchmarks/p7_rust_export.py` → `benchmarks/p7_rust_export.json` builds a generated crate
and executes it, comparing with `fhe_circuit.simulate` on the same integer inputs:

| Measurement | Result |
| :--- | :--- |
| Toolchain | rustc/cargo 1.101.0 (stable + `RUSTC_BOOTSTRAP=1`), `concrete`/`concrete-macro` 2.10.1-rc1, `cxx` 1.0.156 |
| `cargo build` (debug, fresh crate dir) | 19.4 s |
| binary | 8,557,976 B |
| generated `main` on all-zero input | run 1.04 s; dims `[1, 2, 1]`, values `[15, 0]` — equals `simulate` |
| argv driver on 5 quantized rows (both classes) | 5/5 equal to `simulate`; outputs `[15, 0]` / `[0, 15]` differ by class |

Measured build requirements (in the generated crate README and recorded):

- **Nightly Rust** (or `RUSTC_BOOTSTRAP=1`): `concrete`/`concrete-macro` 2.10.1-rc1 use
  `#![feature(file_lock)]`; stable rustc refuses it with E0554.
- **OpenSSL development headers** (`curl` → `openssl-sys`) or `OPENSSL_DIR`.
- **`cxx` pinned exactly** (`1.0.156`): the prebuilt `libConcreteRust.so` exports un-hashed
  cxxbridge symbols while newer cxx crates prefix a bridge hash — the proc-macro dylib
  then fails to load (`can't find crate for concrete_macro`).
- **`build.rs`** reads concrete's `DEP_CONCRETE_BUILD_DIR`, links `-lomp` (the static MLIR
  artifact references `__kmpc_barrier`) and adds an rpath to the downloaded binaries.
- **`crates.io` and GitHub releases reachable** (cargo fetches crates; concrete's build
  script downloads `cpu-binaries-linux-x86_64.zip`).
- **`composition_rules.json` adaptation**: concrete-python writes `null` when there are no
  rules and concrete-macro deserialises the member as a list, panicking on `null`; the
  crate copy rewrites that member to `[]`. The bundle's artifact is never modified.

### Notes and limitations

- **The generator does not build the crate**; `cargo build` in the consumer's environment
  is still the gate. HESurrogate's benchmark does one build+run per configuration; the
  crate's README and manifest gaps state that.
- Identifier naming and the generated call arity are `concrete-macro`'s beta API; the
  generated `main.rs` is pinned to 2.10.1-rc1's rules and the artifact is the source of
  truth.
- The Rust-vs-simulation evidence is one harness over 5 quantized rows plus the zero input
  — not a two-keygen, encrypted-execution proof and not a bit-exactness theorem.
- The Tier-2 test `tests/bundle/test_rust_export_build.py` builds and runs the crate but
  skips when no `cargo` is on `PATH` (the default nightly CI and Docker image have no Rust
  toolchain).

## TFHE-rs ciphertext interoperability (experimental — blocked upstream)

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
| `predict(fhe="execute")` vs plaintext | — | **wrong, nondeterministic labels, 3 of 5 disagree** |

At the deployment boundary:

| Measurement | Result |
| :--- | :--- |
| `FHEModelClient.get_serialized_evaluation_keys(include_tfhers_key=True)` | returns a large TFHE-rs key, or **aborts** with `malloc(): corrupted top size` in `_concretelang` |
| `FHEModelServer(path)` | `_tfhers_bridge is None` (concrete-ml 1.9.0 sets it to `None` in `__init__`) |
| `tfhers.bridge.import_value(<radix ct>)` | panic `the size limit has been reached`, interpreter aborted (SIGABRT, shell exit 134) |

**Root cause (measured 2026-12-25): a TFHE-rs version skew.** `concrete-python` 2.10.0 and
2.11.0 both bundle the Rust `tfhe 0.10.0` crate, while `concrete-ml-extensions` — the only
source of TFHE-rs keys and radix ciphertexts for the Python layer — is built against a
later TFHE-rs git revision (`1ec21a5` in 0.1.9, `ec7831` in 0.2.0). `concrete-python`
2.11.0 does **not** lift the block; every measured combination fails:

| `concrete-python` | `concrete-ml-extensions` | Measured result |
| :--- | :--- | :--- |
| 2.10.0 | 0.1.9 (the concrete-ml pin) | execute returns wrong, nondeterministic labels |
| 2.11.0 | 0.1.9 | execute returns wrong labels |
| 2.11.0 | 0.2.0 | aborts: `UnexpectedEof` panic in concrete-cpu |
| 2.10.0 | 0.2.0 | same `the size limit has been reached` abort as the probe |

The earlier parameter-mismatch explanation was a symptom: the compiled circuit's input
LWE dimension is 2048 (GLWE polynomial 1024) while `get_crypto_params_radix()` reports an
834-dimension / polynomial-2048 keyset, and `import_value` panics on a one-element input
(its batched path succeeds but returns the wrong-label result). Concrete's manual scopes
the Python TFHE-rs ciphertext feature to **Concrete v2.11+** (`concrete-ml==1.9.0` pins
`concrete-python==2.10.0`), and its v2.11 Rust-integration guide documents a *different,
Rust-side* route: a Python `tfhers.TFHERSIntegerType` on a real TFHE-rs v0.10 parameter
set plus the Rust `tfhe` 0.10 crate (`KeysetBuilder::with_key_for_<func>_<idx>_arg`),
without `concrete-ml-extensions`. That route is not integrated here.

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

- TFHE-rs support is blocked upstream by the `concrete-ml-extensions` / `tfhe` version
  skew; the version refusal stays in place until the Python execution path is measured
  working (concrete-python 2.11.0 alone does not change it, measured).
- The Concrete ≥ 2.11 Rust-side TFHE-rs route (`tfhers.TFHERSIntegerType` + `tfhe` 0.10
  crate) is documented upstream but not implemented or exported by HESurrogate.
- No shared-secret-key flows are implemented (both Concrete-initiated and TFHE-rs-initiated
  key exchange need the import path that aborts).
- No conversion-latency telemetry: the conversion loop is what aborts. Only structural costs
  (`size_of_inputs`/`size_of_outputs`, PBS count) are recorded.
