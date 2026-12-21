# Phase 7 — Rust export and TFHE-rs interoperability

Phase 7 asks for two things that look symmetrical and are not:

1. ship the compiled circuit in a form a **Rust** program can consume, and
2. let a model speak the **TFHE-rs radix ciphertext** format so an external TFHE-rs
   pipeline can keep computing on its outputs.

The first is a packaging problem, and the packaging was already correct. The second is an
interoperability claim, and on the versions this project is required to pin, the claim is
false: the format compiles, and then either returns wrong labels or aborts the process.
This note records what was measured, what ships, and what is deliberately refused.

## 1. Why the Rust export is a small change, not a new format

`concrete-python` can serialise a compiled server two ways: as a native shared library
(``.so``, bound to one architecture) or as **MLIR** plus the compilation configuration.
`fhe_circuit.server.save(path, via_mlir=True)` writes the second — ``circuit.mlir``,
``configuration.json``, ``client.specs.json``, ``composition_rules.json``,
``is_simulated``, ``versions.json`` — and the ``concrete_macro::from_concrete_python_export_zip!``
macro unpacks exactly that zip, re-compiles the MLIR at build time and generates Rust
client/server stubs for its functions.

Measured: concrete-ml's ``FHEModelDev.save()`` already defaults to ``via_mlir=True``
(``concrete/ml/deployment/fhe_client_server.py:286``), so **every ``.hebundle`` this
project has ever written already carries a Rust-importable ``server.zip``**. Phase 7.1
therefore does not re-save the circuit; it

* proves which of the two shapes a given zip has, with an actionable error for the native
  case instead of a missing-file error inside the macro;
* generates a crate around it (``Cargo.toml``, ``src/main.rs``, ``README.md``) from the
  artifact's own ``client.specs.json`` — function name, abstract input shapes, encodings —
  so nothing in the Rust side is hand-typed from this document;
* records the crate in the manifest with per-file SHA-256, so ``verify_he_bundle`` catches a
  crate whose ``server.zip`` or ``main.rs`` was swapped after the bundle was written.

Decisions:

- **Crate inside the bundle (``rust/``), not beside it.** A bundle is a self-contained
  directory whose checksums travel with it; a crate next to it would drift.
- **No timestamps, sorted keys, deterministic output.** A generated crate is testable only
  if regenerating it from the same ``server.zip`` gives the same bytes, so
  ``export_rust_crate`` is compared byte-for-byte in the test suite.
- **Generated ``main.rs`` stays small and literal.** Keygen, then one client/server stub
  pair per function with the input tensor built from the artifact's abstract shape. Anything
  the macro names differently is a beta-API problem the reader resolves with ``cargo doc``;
  inventing a wrapper API here would hide that.
- **Rejected: re-saving the circuit with ``via_mlir=True`` explicitly.** It would look like
  work and change nothing. The measurement says the default is already right, and
  ``fhe_circuit.server.save(..., via_mlir=True)`` fails on a *loaded* server anyway
  (``Loaded server objects cannot be saved again via MLIR``).

Measured on a 4-bit depth-3 tree bundle (`benchmarks/p7_interop.json`):

| Artifact | Bytes |
| :--- | ---: |
| ``server.zip`` (MLIR export) | 3,303 |
| … of which ``circuit.mlir`` uncompressed | 5,020 |
| ``rust/`` crate total | 10,256 |
| ‑ ``Cargo.toml`` / ``src/main.rs`` / ``README.md`` / ``rust_export.json`` | 366 / 1,680 / 1,851 / 1,056 |

``HEModelBundle.save(..., rust_export=True)`` costs 0.028 s and ``verify_he_bundle`` 0.0002 s,
including the crate's five digests. The export describes one function
(``_lambda__proxy``), input shape ``[1, 8]`` at integer width 6, output ``[1, 3, 1]`` at
width 4 — read from the artifact, not from the Python model.

## 2. Why the TFHE-rs path is refused rather than documented as supported

`concrete.fhe.tfhers` exists in ``concrete-python`` 2.10.0, and concrete-ml 1.9.0 exposes
``ciphertext_format="tfhe-rs"`` for 8-bit ``DecisionTreeClassifier`` /
``RandomForestClassifier`` / ``XGBClassifier``. Compilation works. Everything after it does
not:

| Measurement (depth-3, 8-feature, 3-class tree; 200 rows) | Concrete format | TFHE-rs radix format |
| :--- | ---: | ---: |
| ``compile()`` wall time | 0.49 s | 1.34 s |
| programmable bootstraps | 78 | 137 |
| ``circuit.size_of_inputs`` | 192 B | 768 B |
| ``circuit.size_of_outputs`` | 49,176 B | 196,704 B |
| ``predict(fhe="simulate")`` | works | ``ValueError: Simulation with TFHE-rs ciphertext inputs/outputs is not yet implemented`` |
| ``predict(fhe="execute")`` vs plaintext | — | **wrong labels, 3 of 5 disagree** |

and at the deployment boundary:

| Measurement | Result |
| :--- | :--- |
| ``FHEModelClient.get_serialized_evaluation_keys(include_tfhers_key=True)`` | returns (≈123 MB TFHE-rs key), or **aborts** with ``malloc(): corrupted top size`` in ``_concretelang`` |
| ``FHEModelServer(path)`` | ``_tfhers_bridge is None``: concrete-ml 1.9.0's ``__init__`` calls ``load()`` and then overwrites ``self._tfhers_bridge = None`` (``fhe_client_server.py:112-130``) |
| ``tfhers.bridge.import_value(<radix ct>)`` | panic ``the size limit has been reached`` (concrete-cpu C API), interpreter aborted (SIGABRT, shell exit 134), 3.1 s |
| same call, minimal ``fhe.module()`` without concrete-ml | identical panic — so this is not concrete-ml's plumbing |

**Root cause, measured, not guessed.** The compiled circuit's input LWE dimension is
**2048** (GLWE polynomial 1024), while ``concrete_ml_extensions.get_crypto_params_radix()``
— the only source of TFHE-rs parameters reachable from Python on this pin — describes a
**834**-dimension / polynomial-2048 / ``pbs_base_log=23`` keyset:

```text
compiled keyset   lweSecretKeys: [{lweDimension: 2048}, …],
                  lweBootstrapKeys: [{levelCount: 1, baseLog: 23, glweDimension: 2, polynomialSize: 1024}]
radix params      lwe_dimension: 834, polynomial_size: 2048, pbs_base_log: 23, pbs_level: 1
```

A ciphertext produced with the second cannot fit the buffer the first allocates, which is
exactly the "size limit" panic. Concrete's own manual scopes TFHE-rs ciphertext
interoperability to **Concrete v2.11+** — a version this project cannot move to, because
``concrete-ml==1.9.0`` pins ``concrete-python==2.10.0`` and that wheel is compiled against
the pinned numpy/BLAS surface.

Decisions:

- **The refusal is expressed as a version boundary in data.** ``tfhe_rs_status`` compares
  the installed ``concrete-python`` against ``TFHERS_MIN_CONCRETE_VERSION`` (2.11). When the
  pin moves, the refusal lifts by itself rather than needing a code edit — and the test that
  pins the abort will fail at the same moment, which is the reminder to re-measure.
- **Structural refusals before stack refusals.** A ``LogisticRegression`` or an ``n_bits=6``
  tree is rejected on its own merits, with the estimator and bit width named, instead of
  concrete-ml's bare ``AssertionError``. ``allow_unmeasured_tfhe_rs=True`` bypasses only the
  *stack* refusal; it never permits an invalid request.
- **A TFHE-rs circuit cannot be bundled.** ``HEModelBundle.save`` refuses it: packaging an
  artifact whose only execution path aborts is not a bundle, it is a trap. Verified by test
  (the opt-in circuit compiles, then the save raises and no directory is created).
- **The abort is pinned in a subprocess.** ``tests/compiler/test_tfhers_upstream_block.py``
  runs a probe that compiles a two-line module and imports a radix ciphertext, then asserts
  ``returncode != 0`` **and** the panic text. Calling that code inside pytest would take the
  session down with it. If it ever starts succeeding, the test fails and says to re-measure.

## 3. Deliberate non-goals

- **No Rust toolchain verification.** ``cargo``/``rustc`` are absent on the generating host
  and ``crates.io`` returns 403 through its proxy, so the crate is never built here. The
  generated ``README.md`` and the manifest's ``known_gaps`` both say so; the first
  ``cargo build`` is the real gate. Writing "verified" for an unbuilt crate would be the
  exact confusion this repository's invariants forbid.
- **No Rust-vs-simulation comparison.** That needs a working crate and at least two
  keygens, i.e. the Phase 3 gate re-run in Rust. Not attempted.
- **No shared-secret-key flows for TFHE-rs.** The plan lists Concrete-initiated and
  TFHE-rs-initiated key exchange. Both require the import path that panics; there is nothing
  to test.
- **No conversion-latency telemetry.** The plan asks to surface it in experiment telemetry.
  The conversion loop is the one that aborts, so a latency number from here would be a
  number from a run that died. What is recorded instead is the structural cost
  (``size_of_inputs``/``size_of_outputs``, PBS count) that the search can act on.
- **No ``--rust-export`` CLI flag.** The project has no CLI: ``HEModelBundle.save`` is the
  single entry point, so the option is ``save(..., rust_export=True)`` rather than a flag
  invented for one call site.

## 4. Honest gaps

- The crate scaffold's identifier naming is unverified against ``concrete-macro``'s beta
  API. The artifact's function name (e.g. ``inference_to_compile``, ``_lambda__proxy``) is
  used verbatim; whether the macro exposes it under that path is exactly what the first
  build decides.
- The crate pins ``concrete = "=2.10.1-rc1"``, the version Concrete's manual pairs with
  ``concrete-python`` 2.10. Availability of that exact crate version is unverified here.
- TFHE-rs support is **blocked upstream**, recorded as the entry condition on the Phase 7.2
  tracker item, in the same shape as the arm64 block on P0.2. The structural gate and the
  refusal ship now; the execution half ships when the pin moves to concrete ≥ 2.11.
- ``fhe_provenance`` used to hardcode ``ciphertext_format: "concrete"``. It now reads the
  pipeline's own state, because a hardcoded field is a claim that cannot disagree with
  reality and therefore also cannot be checked.

## 5. What the suite pins

| Test | Tier | Claim |
| :--- | :--- | :--- |
| ``tests/bundle/test_rust_export.py`` | fast | a bundle's ``server.zip`` is an MLIR export; a native zip is refused with the ``via_mlir`` explanation; the crate is complete and byte-deterministic; manifest digests catch a swapped ``main.rs`` |
| ``tests/adapters/test_tfhers.py`` | fast (+1 ``fhe_compile``) | format coercion; 8-bit trees pass structurally, 6-bit trees and non-trees do not; the stack refusal names the mechanism; ``compile`` refuses by default; the opt-in circuit compiles and cannot be bundled |
| ``tests/compiler/test_tfhers_upstream_block.py`` | ``fhe_compile`` | the radix import aborts the interpreter with ``the size limit has been reached`` |

Counts at the time of writing: 26 new tests — 25 in the fast tier, 1 ``fhe_compile``-marked
(the opt-in circuit) — plus the ``fhe_compile`` subprocess gate. The fast tier went from 243
to 268 passing tests; the full suite (278, ten Tier-2 tests) passes on this host.
