# Phase 2 — FHE-aware surrogate optimization

Implementation design for `hesurrogate_implementation_plan.md` §2 Phase 2 (P2.1–P2.5).
Status: **P2.1–P2.5 landed.**

## Decisions

### D1 — Depend on SKSurrogate, do not vendor it

`SKSurrogate==0.8.2` (PyPI) imports cleanly in our pinned environment (`numpy 1.26.4`,
`scikit-learn 1.5.0`, `pandas 2.0.3`, `scipy 1.17.1` unchanged after install) and declares
`numpy>=1.22 / scipy>=1.10 / pandas / scikit-learn>=1.5 / joblib / peewee / tqdm`.

Consequences:

- `hesurrogate` gains a hard dependency on `SKSurrogate>=0.8.2`; the environment must install it with
  `--no-deps` for the big three (numpy/scipy/sklearn/pandas stay at our pins) and then add only
  `peewee` + `tqdm`.
- Phase 2 subclasses SKSurrogate rather than reimplementing `SurrogateRandomCV`, `EOA`/`AML`,
  `BaseSample`, the audit export and the checkpoint machinery. Duplicating ~3 k lines of tuned search
  code would guarantee divergence.

### D2 — FHE scoring plugs in at the estimator, not the scorer

`SurrogateRandomCV.fit` delegates fold evaluation to
`sklearn.model_selection._validation._fit_and_score` with `self.scorer_`, so the only clean hooks are
(a) the estimator that is fitted/scored and (b) the scorer object.

Chosen shape: **the estimator compiles and predicts in simulation mode; the scorer adds constraints.**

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

Why not score inside the wrapper: `make_scorer` needs `_sign`/`_score_func` to pass
`check_scoring_direction` (SKSurrogate rejects bare callables to avoid sign inversion), and keeping
the metric in sklearn's hands means `accuracy`, `f1`, `neg_mean_absolute_error` all work unchanged.

Why not compile on the validation fold: it is the classic silent leak — the circuit's input bounds and
cryptographic parameters would be shaped by the data used to report the score.

### D3 — Structural constraints before fit, numeric constraints after compile

- **Before fit (cheap, `forbidden=` / `BaseSample.ineqs`)**: things derivable from the parameter vector
  alone — `p_error` XOR `global_p_error`, comparison budget (`max_depth × n_estimators`), `n_bits`
  bounds, rounding-vs-depth policy. A rejected candidate costs no fit.
- **After compile (scorer guard)**: `max_bit_width`, simulated latency proxy, compile failure — they
  need a real circuit. Recorded on the estimator, never raised, so the search penalises instead of
  crashing (P2.3).

## Subtask mapping

| Task | Deliverable | File |
| :--- | :--- | :--- |
| P2.1 | FHE hyperparameter domains, translation to compile kwargs, structural forbidden rules | `hesurrogate/core/search_space.py` |
| P2.2 | `FHEScoringPipeline`: fit → **fit-fold calibration** → compile → simulate predict → telemetry | `hesurrogate/core/evaluation.py` |
| P2.3 | Failure/overflow handling: compile failure → sentinel score + recorded reason; bit-width guard | `hesurrogate/core/evaluation.py`, `objective.py` |
| P2.4 | `circuit_profile()` (traced op counts, bits, p_error) + constrained/scalarised objective factory | `hesurrogate/core/objective.py` |
| P2.5 | `FHESurrogateSearch(SurrogateRandomCV)` with FHE defaults + `to_audit_dict()["fhe"]` block; EOA/AML structure validation | `hesurrogate/core/search.py` |

## Finding that changed P2.1 — `rounding_threshold_bits` is not universal

Measured while wiring P2.2: `concrete.ml.sklearn` estimators' `compile()` accepts
`configuration, ciphertext_format, artifacts, show_mlir, p_error, global_p_error, verbose, device`
— **no `rounding_threshold_bits`**. The knob exists only on `concrete.ml.torch.compile`
(`compile_torch_model`, `compile_brevitas_qat_model`, `compile_onnx_model`), i.e. it belongs to the
Phase 1.3 adapters, not to the sklearn catalogue.

Consequences, all now enforced in code:

- `FHEParameterSpace.rounding_bits` defaults to `(None,)`; widening it is an explicit act for
  adapter-backed pipelines — `FHEParameterSpace.for_adapters()` does exactly that
  (`(None, 4, 6)`), and Phase 1.3's `TorchPTQAdapter`/`BrevitasQAT*`/`ONNXFHEAdapter` are the
  terminals that accept the knob (`docs/phase1-3-design.md`).
- `SplitFHEPipeline.supports_rounding_threshold_bits()` introspects the terminal estimator, and
  `compile(rounding_threshold_bits=…)` raises a `ValueError` naming where the knob *does* live instead
  of letting a `TypeError` escape from inside Concrete.
- `FHEScoringPipeline` records that rejection as trial telemetry (`fhe_failure_`, `fhe_mode_ =
  "clear_fallback"`), so a mis-specified space costs trials rather than aborting the search.

## Failure policy (P2.3, landed with P2.2)

A candidate whose circuit cannot compile does not raise: `FHEScoringPipeline.fit` catches it, records
`fhe_failure_` (exception summary), sets `fhe_mode_ = "clear_fallback"`, and still returns plaintext
predictions so the fold yields a finite score. The scorer (P2.4) rejects on the recorded telemetry.
This is deliberate: an exception here would surface as an unexplained `nan`, and a silent plaintext
fallback that scored like a clean candidate would be worse than either.

## P2.4 — what the profiler can and cannot see

Measured on this stack while wiring the objective:

| circuit | `programmable_bootstrap_count` | `max_integer_bit_width` | traced nodes |
| :--- | ---: | ---: | ---: |
| `LogisticRegression` (4 features, n_bits=4) | 0 | 11 | 9 |
| `DecisionTreeClassifier` (depth 3) | 15 | 6 | 24 |
| `RandomForestClassifier` (3 x depth 2) | 66 | 6 | 24 |

So AGENTS.md's "no PBS/TLU counts" is a statement about the **traced op-graph**, and it is
correct there: the traced graph of the tree above contains `Input` 1, `Constant` 8, `Generic` 15
— no PBS node exists before lowering. The **compiled circuit** exposes
`programmable_bootstrap_count`, `key_switch_count`, `complexity` and `circuit.statistics` with
Concrete's own numbers, and that is what `circuit_profile()` reads. The distinction is now
enforced by which object the profiler accepts: an uncompiled target reports
`is_compiled=False` and `None` counters rather than zeros.

Latency stays a proxy: `FHEObjective` times `predict_simulate` per row and labels it
`"simulated (fhe='simulate') wall clock per row; NOT encrypted latency"`.

## P2.5 — per-fold telemetry has a real limit

`SurrogateRandomCV` returns **scores** from its fold workers, not estimator state. So with
`n_jobs != 1` the circuit metrics of a single fold cannot reach the parent process at all.
Rather than pretend otherwise:

* `FHESurrogateSearch` defaults to `n_jobs=1` (compilation is the dominant cost and
  concrete's compiler is single-threaded anyway);
* `to_audit_dict()["fhe"]["per_fold_telemetry"]` carries `complete: false` when the ledger
  came back empty, and names `n_jobs` so a reader can see why;
* per-trial **parameters** are always available (`evaluation_history_` records them), so the
  audit still shows which bit-widths and error rates were sampled per trial, and which trials
  were penalised (score `+FHEPenalty` after the search's sign flip).

`AML` is structural screening only. Its inner search fits a plain sklearn pipeline, so
`FHEAML`'s scores are plaintext and `to_audit_dict()["fhe"]["scores_are"] = "plaintext"`
says so. What `FHEAML` *does* enforce is the boundary: every predictive config entry must be
a catalogue class path (matched on the dotted path — `sklearn.linear_model.LogisticRegression`
and `concrete.ml.sklearn.LogisticRegression` share a name and only the second compiles), and
`_validate_sequence` allows exactly one FHE estimator, terminal.

## Bug found mid-search: a sampled endpoint outside the closed range

`Real(1e-4, 1e-1)` returned `0.10000000000000002`; the strict range check in
`compile_kwargs` rejected it, the wrapper recorded `clear_fallback`, and the candidate was
penalised for a sampling artefact. `compile_kwargs` now allows a relative ULP slack
(`1e-9`) and clips into the interval. A rate genuinely outside the space still raises.

## Non-negotiable rules (inherited from AGENTS.md)

1. `predict()` stays plaintext by default; only `FHEScoringPipeline` opts into simulation, and its
   name says so.
2. Every reported score carries its mode (`clear` / `simulate`) and its telemetry block.
3. No unmeasured claims: latency is reported as a **proxy** (simulated wall time) unless real encrypted
   execution was run; no PBS/TLU counts (not in the traced graph).
4. Calibration data for a fold is that fold's **training** split, fingerprinted via
   `SplitFHEPipeline.compile`.

## Acceptance criteria

- **P2.1**: domains produce SKSurrogate-compatible `Integer`/`Real`/`Categorical` objects; forbidden
  rules reject `p_error`+`global_p_error` and over-budget tree shapes; translation emits
  `{"rounding_threshold_bits": {...}}` from flat search parameters.
- **P2.2**: `SurrogateRandomCV(estimator=FHEScoringPipeline(...), scoring="accuracy")` runs end to end
  on a toy tabular problem; every trial records `fhe` telemetry; scores differ from plaintext scores
  (proving simulation is really used, not silently bypassed).
- **P2.3**: a candidate whose circuit overflows the bit budget scores a floor value, the reason is
  recorded, and the search completes; a compile failure does not abort the run.
- **P2.4**: profile exposes `max_integer_bit_width`, `p_error`, traced op counts; objective wrapper
  enforces `max_bit_width <= budget` and a latency proxy budget.
- **P2.5**: `to_audit_dict()` stays `json.dumps`-able and gains an `fhe` section with bit-widths,
  `p_error`, clear-vs-simulate delta and overflow counts.

## Risks

- **Simulate-vs-execute is stochastic** (see AGENTS.md): a simulated score for a rounding-heavy
  candidate is a random variable. P2.2 records a single compile per fold for now; P1.3 must decide
  whether to average k compiles (open question 4 on Vikunja P1.3).
- Compilation inside CV is the dominant cost. Keep `min_evals` small and cap estimator size via the
  comparison budget; document the cost per candidate in the benchmark suite (P8.2).
- `SKSurrogate` is a moving target (0.8.2 today). Pin it in `requirements-core.txt` and re-run the
  Phase 2 tests after any bump — the hooks used here (`forbidden`, `conditional`, `callbacks`,
  `to_audit_dict`) are stable API, but `_fit_and_score` usage is sklearn-internal.
