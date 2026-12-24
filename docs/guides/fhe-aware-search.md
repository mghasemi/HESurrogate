# FHE-aware hyperparameter search

HESurrogate extends SKSurrogate's surrogate-assisted search (`SurrogateRandomCV`) and
evolutionary search (`EOA`/`AML`) with FHE-aware parameter domains, simulation-based fold
scoring and circuit-budget penalties.

## How the pieces fit

```
SurrogateRandomCV(estimator=FHEScoringPipeline(...), scoring=make_fhe_scorer(...))
                        │                                 │
   fit(X_tr, y_tr):     │                                 │
     SplitFHEPipeline.fit            ── plaintext       │
     .compile(X_tr)                  ── CALIBRATION = TRAIN FOLD ONLY (no leakage)
     record telemetry_               ── bits, p_error, compile s, failure reason
   predict(X_va): predict_simulate   ── quantised + PBS noise
                                                           │
                                  reads estimator.telemetry_, applies
                                  max_bit_width / latency / failures → penalty
```

Key facts:

- The **estimator** (`FHEScoringPipeline`) fits, calibrates on the training fold, compiles
  and predicts in simulation mode.
- The **scorer** adds numeric constraints (bit-width, latency proxy, compile failures) from
  the estimator's recorded telemetry, keeping sklearn metrics (`accuracy`, `f1`,
  `neg_mean_absolute_error`, …) unchanged.
- Calibration always uses the fold's **training** split, never the validation fold, so the
  circuit's input bounds are not shaped by the data used to report the score.

## Search space

`hesurrogate.core.search_space` builds SKSurrogate-compatible parameter domains
(`Integer`/`Real`/`Categorical`) for the FHE half of the space:

- `n_bits` bounds, `p_error` / `global_p_error`, rounding policy, `max_depth` /
  `n_estimators` shapes, and adapter parameters;
- **structural forbidden rules** reject cheaply before fitting anything: `p_error` and
  `global_p_error` are mutually exclusive, and tree shapes beyond the comparison budget
  (roughly `max_depth × n_estimators`) are refused;
- `fhe_domains(space)` translates flat search parameters into `compile()` keyword
  arguments, including `{"rounding_threshold_bits": {...}}`.

`rounding_threshold_bits` exists only on the torch/Brevitas/ONNX adapters, not on
`concrete.ml.sklearn` estimators. `FHEParameterSpace.rounding_bits` defaults to `(None,)`;
`FHEParameterSpace.for_adapters()` widens it to `(None, 4, 6)`. A mis-specified space does
not abort the search — the trial records the rejection as telemetry.

## Failure and overflow handling

A failed compile does not raise out of cross-validation. `FHEScoringPipeline.fit` catches
it, records `fhe_failure_` (exception summary), sets `fhe_mode_ = "clear_fallback"`, and
still returns plaintext predictions so the fold yields a finite score. The scorer then
penalises the candidate on that recorded telemetry. Every reported score carries its mode
(`clear` or `simulate`) and its telemetry block.

## Profiling a circuit

`hesurrogate.core.objective.circuit_profile(target)` reads the **compiled** circuit:

- `max_integer_bit_width` (from `circuit.graph.maximum_integer_bit_width()`)
- `programmable_bootstrap_count`, `key_switch_count`, `complexity`, and `circuit.statistics`
- the traced op counts

The compiled circuit is the object that has PBS counts; the traced op-graph has no PBS
node before lowering. An uncompiled target reports `is_compiled=False` and `None` counters
rather than zeros.

`FHEObjective` wraps a profiler with budgets: `max_bit_width`, a compile-failure penalty,
and a latency proxy. The latency proxy is the `predict_simulate` wall clock per row and is
labelled as such — it is **not** encrypted latency.

Reference circuit profiles on the development host:

| Circuit | `programmable_bootstrap_count` | `max_integer_bit_width` | Traced nodes |
| :--- | ---: | ---: | ---: |
| `LogisticRegression` (4 features, `n_bits=4`) | 0 | 11 | 9 |
| `DecisionTreeClassifier` (depth 3) | 15 | 6 | 24 |
| `RandomForestClassifier` (3 × depth 2) | 66 | 6 | 24 |

## Running a search

```python
from hesurrogate.core.evaluation import FHEScoringPipeline
from hesurrogate.core.search import FHESurrogateSearch

search = FHESurrogateSearch(
    estimator=FHEScoringPipeline(pipeline),
    max_iter=5,
    min_evals=3,
    cv=3,
    max_bit_width=24,      # reject candidates that overflow the accumulator
    random_state=0,
).fit(X, y)

audit = search.to_audit_dict()
audit["fhe"]["best"]["profile"]["programmable_bootstrap_count"]
```

`FHESurrogateSearch` subclasses SKSurrogate's `SurrogateRandomCV` and adds FHE defaults plus
an `fhe` section in `to_audit_dict()`: the best profile, per-trial parameters, clear-vs-
simulate deltas, overflow and failure counts, and the calibration provenance.

### Per-fold telemetry limit

SKSurrogate's fold workers return scores, not estimator state, so with `n_jobs != 1` the
per-fold circuit metrics cannot reach the parent process. `FHESurrogateSearch` therefore:

- defaults to `n_jobs=1` (compilation dominates and Concrete's compiler is single-threaded);
- marks `per_fold_telemetry.complete = false` and records `n_jobs` when the ledger is empty;
- always records the sampled parameters per trial in `evaluation_history_`.

### Evolutionary search (FHEAML)

`FHEAML` performs **structural screening only** — its inner search fits plain scikit-learn
pipelines, so its scores are plaintext and the audit says `scores_are: "plaintext"`. What it
enforces is the boundary: every predictive step must be a catalogue class path (matched on
the dotted path, so `sklearn.linear_model.LogisticRegression` is refused and
`concrete.ml.sklearn.LogisticRegression` is accepted), with exactly one FHE estimator, in
the terminal position.

## Notes

- A sampled rate just outside a closed interval (e.g. `0.10000000000000002` for
  `Real(1e-4, 1e-1)`) is tolerated with a relative ULP slack of `1e-9` and clipped; a rate
  genuinely outside the space still raises.
- Simulated scores for rounding-heavy candidates are not deterministic across compiles (see
  {doc}`examples-and-benchmarks`), so do not treat a one-point CV gap as a ranking.
- Latency is reported as a proxy (simulated wall time) unless real encrypted execution was
  run; PBS/TLU counts come from the compiled circuit, not the traced graph.
- Deriving `p_error`, `n_bits` bounds or the comparison budget is the user's responsibility;
  the search space enforces structure, not domain expertise.
