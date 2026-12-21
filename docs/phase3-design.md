# Phase 3 — calibration, compilation and the verification gate

Implementation design for `hesurrogate_implementation_plan.md` §2 Phase 3 (P3.1–P3.3).
Status: **landed.** Code: `hesurrogate/compiler/stage.py`; tests: `tests/compiler/test_stage.py`
(14 fast, 1 Tier-2).

## Why this is a stage and not a method call

A tuned model and a deployable circuit differ in two ways that both fail *silently*:

1. the circuit's input bounds come from a calibration inputset chosen by the developer, and
2. the circuit's predictions come from quantised arithmetic plus programmable bootstraps.

A search that scores folds with `fhe="simulate"` answers neither question for the final
model, because its folds calibrated on fold-sized training splits. So the stage makes the
choice explicit and measurable: `calibrate` → `compile` → `verify`, each returning a report
that can be attached to a bundle (Phase 4) unchanged.

## P3.1 — calibration reports coverage, it does not assume it

`calibrate()` transforms the raw rows through `client_preprocessor` and reports the
**transformed** bounds — the numbers that actually reach the quantiser — plus a SHA-256
fingerprint of those exact bytes (`inputset_fingerprint`, shared with
`SplitFHEPipeline.compile`).

Findings that escalate to warnings:

| finding | why it matters |
| :--- | :--- |
| `< min_calibration_rows` (default 20) | few rows ⇒ narrow bounds ⇒ overflow on production data |
| a feature constant on the inputset | its quantisation grid collapses; any variation overflows |
| reference rows outside the calibration range | those values are outside the grid by construction |

Coverage is measured against an optional `reference` inputset. Measured on the test fixture
(96 calibration rows, 120 reference rows, both standardized):

```
inside_range_per_feature = [0.9917, 1.0, 1.0, 0.9917]
inside_range_fraction    = 0.9958        → warning: features [0, 3] uncovered
```

A 5-row calibration set against the same reference gives `inside_range_fraction = 0.760`
with two warnings — the failure the plan calls out is easy to produce and now easy to see.
`strict=True` turns those warnings into `CalibrationError`, which is what a release path
should use.

## P3.2 — compilation with artifacts

`compile()` passes the explicit knobs (`p_error` xor `global_p_error`, optional
`rounding_threshold_bits`, `configuration`, `ciphertext_format`, `device`) straight to
`SplitFHEPipeline.compile`, and captures `concrete.fhe.DebugArtifacts` when asked. Files
written on this host for a depth-3 tree:

```
client_parameters.json   environment.txt   mlir.txt            requirements.txt
inference_to_compile.1.initial.graph.txt   inference_to_compile.2.final.graph.txt
inference_to_compile.parameters.txt       inference_to_compile.txt
```

A failed compile is a **result**, not an exception: `CompilationResult(is_compiled=False,
error="RuntimeError: ...")`. The search path already treats compile failure as a trial
outcome (Phase 2.3); the stage keeps the same discipline so a batch of candidates can be
processed and reported.

Measured on this host: depth-3 tree, 96 calibration rows → 0.41 s, 22 programmable
bootstraps, 6-bit maximum integer width. `LogisticRegression` on the same data → ~0.05 s,
0 PBS.

## P3.3 — three claims, compared explicitly

`verify()` compares `predict_clear`, `predict_simulate` and — only when asked —
`predict_fhe`. Two independent comparisons per pair:

* **decisions** (labels / argmax) must agree exactly within `decision_tolerance`;
* **numeric values** must agree within `tolerance`.

Reporting only one hides the other's failure mode: labels can agree while probabilities
drift, and a numeric agreement can still flip a decision at a threshold.

`compare_encrypted=True` **requires `repeats >= 2`** and raises otherwise. Each repeat calls
`circuit.keygen(force=True)` and re-executes, because the measured simulate-vs-execute
divergence on rounding-heavy circuits rides on per-compile key/PBS-table randomness
(AGENTS.md: a 4→8→2 MLP gave `max |sim − exec|` = 0.000, 5.2e-2, 0.000 on three consecutive
runs of identical code and seed). One keygen is not evidence of a stable gate.

Measured, Tier 2 (depth-3 tree, N = 3 rows, two keygens):

| repeat | decisions equal | max \|sim − exec\| | execute (incl. keygen) |
| ---: | :--- | ---: | ---: |
| 0 | yes | 0.0 | 0.72 s |
| 1 | yes | 0.0 | 0.50 s |

That is evidence for *this* circuit on three rows, not a proof of cryptographic correctness —
the wording the plan and AGENTS.md both require.

## API shape

```python
stage = FHECompilerStage(capture_artifacts=True, artifacts_dir="build/artifacts", strict=True)
result = stage.run(pipeline, X_train, X_holdout, reference=X_all,
                   compare_encrypted=True, repeats=2, max_rows=3)
result.passed            # calibration.ok and compiled and verification.passed
result.to_dict()         # JSON-safe; Phase 4 stores it in the manifest
```

`require_verification=False` stops after compilation for the packaging path, where the
release gate is run as a separate gate rather than as part of the build.

## Deliberate non-goals

* No latency claim: `execute_seconds` in the report is wall clock of a 3-row encrypted run
  on a development host, reported for cost, never as a serving latency number.
* No automatic calibration-set selection: the stage reports coverage, it does not pick rows.
  Silently resampling the inputset would hide the decision that matters.
