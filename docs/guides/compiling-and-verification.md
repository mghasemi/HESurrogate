# Compiling and verifying a model

A tuned model and a deployable circuit differ in two ways that both fail silently:

1. the circuit's input bounds come from a calibration inputset you choose;
2. the circuit's predictions come from quantised arithmetic plus programmable bootstraps.

`FHECompilerStage` makes both explicit and measurable through three steps —
**calibrate → compile → verify** — each producing a report that can be stored in a bundle.

## API

```python
from hesurrogate.compiler import FHECompilerStage

stage = FHECompilerStage(capture_artifacts=True, artifacts_dir="build/artifacts", strict=True)
result = stage.run(
    pipeline,
    X_train,                   # calibration inputset
    X_holdout,                 # verification inputset
    reference=X_all,           # optional coverage reference
    compare_encrypted=True,    # also run real ciphertext evaluation
    repeats=2,                 # required when compare_encrypted=True
    max_rows=3,
)

result.passed                  # calibration.ok and compiled and verification.passed
result.to_dict()               # JSON-safe; stored in the bundle manifest
```

Set `require_verification=False` to stop after compilation (for example when the release
gate is run separately from the build).

## Calibration

`calibrate()` transforms the raw rows through `client_preprocessor` and reports the
**transformed** bounds — the numbers that reach the quantiser — plus a SHA-256 fingerprint
of those exact bytes (`inputset_fingerprint`), shared with `SplitFHEPipeline.compile`.

Findings that escalate to warnings:

| Finding | Why it matters |
| :--- | :--- |
| fewer than `min_calibration_rows` (default 20) | narrow bounds ⇒ overflow on production data |
| a feature constant on the inputset | its quantisation grid collapses; any variation overflows |
| reference rows outside the calibration range | those values are outside the grid by construction |

Coverage against an optional `reference` inputset reports, per feature,
`inside_range_per_feature` and `inside_range_fraction`. For example, on a test fixture
(96 calibration rows, 120 reference rows, standardised):

```
inside_range_per_feature = [0.9917, 1.0, 1.0, 0.9917]
inside_range_fraction    = 0.9958        → warning: features [0, 3] uncovered
```

A 5-row calibration set against the same reference gives `inside_range_fraction = 0.760`
with two warnings. With `strict=True`, calibration warnings become `CalibrationError` —
recommended for a release path.

## Compilation

`compile()` passes `p_error` xor `global_p_error`, optional `rounding_threshold_bits`,
`configuration`, `ciphertext_format` and `device` straight to
`SplitFHEPipeline.compile`, and can capture `concrete.fhe.DebugArtifacts`. Files written for
a depth-3 tree:

```
client_parameters.json   environment.txt   mlir.txt            requirements.txt
inference_to_compile.1.initial.graph.txt   inference_to_compile.2.final.graph.txt
inference_to_compile.parameters.txt        inference_to_compile.txt
```

A failed compile is a **result**, not an exception:
`CompilationResult(is_compiled=False, error="RuntimeError: ...")`. This lets a batch of
candidates be processed and reported without aborting.

Reference on the development host: a depth-3 tree with 96 calibration rows compiles in
0.41 s with 22 programmable bootstraps and a 6-bit maximum integer width; a
`LogisticRegression` on the same data takes ~0.05 s and 0 PBS.

## Verification

`verify()` compares three claims explicitly:

- `predict_clear`: quantised graph, FHE disabled;
- `predict_simulate`: compiled circuit replayed without encryption;
- `predict_fhe`: real ciphertext evaluation (only when requested).

Two independent comparisons are made per pair:

- **decisions** (labels / argmax) must agree within `decision_tolerance`;
- **numeric values** must agree within `tolerance`.

Reporting only one hides the other's failure mode: labels can agree while probabilities
drift, and numeric agreement can still flip a decision at a threshold.

`compare_encrypted=True` **requires `repeats >= 2`** and raises otherwise. Each repeat calls
`circuit.keygen(force=True)` and re-executes, because simulate-vs-execute agreement on
rounding-heavy circuits depends on per-compile key/PBS-table randomness — a 4→8→2 MLP with
approximate rounding gave `max |sim − exec|` = 0.000, 5.2e-2, 0.000 on three consecutive
runs of identical code and seed. One keygen is not evidence of a stable gate.

Reference Tier-2 result (depth-3 tree, N = 3 rows, two keygens):

| Repeat | Decisions equal | max \|sim − exec\| | Execute (incl. keygen) |
| ---: | :--- | ---: | ---: |
| 0 | yes | 0.0 | 0.72 s |
| 1 | yes | 0.0 | 0.50 s |

## Notes and limitations

- A passing gate is evidence for *this* circuit on the given rows, not a proof of
  cryptographic correctness.
- `execute_seconds` is wall clock for a 3-row encrypted run on a development host —
  a cost figure, never a serving latency claim.
- The stage reports calibration coverage; it does not pick rows or resample the inputset.
- Verification compares modes; it does not quantify *why* quantisation changed a prediction.
  Use {doc}`explainability` for that.
