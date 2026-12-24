# Explainability, sensitivity and uncertainty

`hesurrogate.explain` answers the question the rest of the library leaves open: *what did
FHE do to this model?* Diagnostics run client-side, on plaintext features, and read the
**simulated** circuit (`predict_simulate`) — never the plaintext model — so every result
reflects quantisation and PBS noise. Every result also records the mode that produced it.

## Modules

| Module | Public API | Answers |
| :--- | :--- | :--- |
| `predictor` | `SimulationPredictor`, `as_predictor`, `CLAIMS` | one funnel from a diagnostic to predictions, with four modes |
| `importance` | `permutation_importance`, `partial_dependence`, `local_explanations` | which features the circuit uses; how the response moves with one feature; per-row occlusion attributions |
| `ale` | `ale_curve`, `accumulated_local_effects` | local, bin-wise effect of a feature (not averaged away like PDP) |
| `sensitivity` | `sensitivity_indices` | Sobol `S1`/`ST`, Morris `mu_star`/`sigma`, moment-independent $\delta$ |
| `conformal` | `split_conformal_regression_interval`, `split_conformal_prediction_sets` | split-conformal intervals and LAC prediction sets on simulated outputs |
| `nested` | `nested_cv_score` | outer-fold score of the whole fit → compile → simulate procedure |
| `fidelity` | `fhe_fidelity_report`, `circuit_statistics` | float-vs-simulated agreement, MAE/RMSE shift, ECE drift, circuit counters |
| `report` | `build_report`, `ExplainabilityReport` | Markdown / JSON / LaTeX / PDF / ZIP report with an **FHE configuration & limitations** section |

Importing `hesurrogate.explain` does not import `concrete`, `torch`, `SALib` or
`matplotlib`; those are imported lazily when the specific diagnostic runs.

## Prediction modes and their claims

Diagnostics accept a pipeline, a bundle or a predictor and coerce it with `as_predictor`.
Nothing calls `predict_clear` behind your back.

| Mode | What executes | Claim |
| :--- | :--- | :--- |
| `float` | the stored unquantised estimator (`predict_float` / `predict_proba_float`) | the reference the circuit is compared against |
| `clear` | quantised graph, `fhe="disable"` | quantisation applied, nothing encrypted |
| `simulate` | quantised circuit, Virtual Library | quantisation + PBS noise, **not encryption** |
| `execute` | encrypted TFHE | the only encrypted claim; opt-in, needs a keygen |

Note that `predict_clear` executes Concrete ML's **quantised** graph with FHE disabled; it
is not the unquantised model. For example, a 2-bit logistic regression gave
`predict_clear == predict_simulate` on every row while the genuine float model flipped 8 of
120 labels.

Concrete ML is not uniform about which input representation the float reference was fitted
on: linear/GLM estimators keep `sklearn_model` fitted on raw features, while tree estimators
quantise inputs first and fit on the snapped values. `float_representation(X)` reports which
representation reproduces `predict_clear` (decided by measurement and recorded in the
fidelity report; defaults to raw features on a degenerate sample).

## Fidelity report

```python
from hesurrogate.explain import fhe_fidelity_report

report = fhe_fidelity_report(pipeline, X, y, reference=X)
print(report["agreement"], report["mae_shift"], report["ece_drift"])
print(report["circuit"])           # counters from the compiled circuit
```

The report compares the float reference against the simulated circuit: label agreement,
probability MAE/RMSE shift, expected-calibration-error drift, and circuit counters
(`programmable_bootstrap_count`, `maximum_integer_bit_width`, `complexity`) read from the
compiled circuit.

`circuit_statistics()` returns the counter block on its own.

## Importance, ALE, local explanations

```python
from hesurrogate.explain import permutation_importance, partial_dependence, ale_curve

imp = permutation_importance(pipeline, X, y, n_repeats=5, random_state=0)
pdp = partial_dependence(pipeline, X, features=[0, 1], grid_points=25)
ale = ale_curve(pipeline, X, features=[0, 1], n_bins=20)
```

Every diagnostic takes a fitted pipeline (or bundle) and evaluates the simulated circuit
once per query row. This is the dominant cost: partial dependence at 25 grid points across
120 rows means 3 000 simulated predictions.

## Sensitivity

```python
from hesurrogate.explain import sensitivity_indices

sobol = sensitivity_indices(pipeline, X, method="sobol", n_samples=128, features=[0, 2])
```

- **Sobol** (`S1`/`ST`) and **Morris** (`mu_star`/`sigma`) work through SALib.
- **$\delta$** is computed locally (Borgonovo 2007; Plischke, Borgonovo & Smith 2013,
  eqn 26). SALib 1.5.1's δ estimator calls `np.trapezoid`, which does not exist in the
  pinned numpy 1.26.4, so the local estimator replaces it.
- A circuit consumes every feature, so you select which factors vary; the rest are held at
  their observed **median** — a conditional analysis, not the full-variance indices.
- Sampling bounds default to the observed min/max. Draws outside the compiled inputset
  overflow the quantised input.

## Conformal uncertainty

```python
from hesurrogate.explain import split_conformal_regression_interval

interval = split_conformal_regression_interval(pipeline, X_cal, y_cal, X_test, alpha=0.1)
```

The point prediction is the simulated circuit, so the width carries quantisation and PBS
error. The calibration level is

$$
q = \operatorname{quantile}\!\left(|y - f_{\text{sim}}(x)|,\;
      \frac{\lceil (n+1)(1-\alpha)\rceil}{n}\right)
$$

When that level exceeds 1 (too few calibration rows to certify $\alpha$), the quantile is
`inf` and the interval is the whole line rather than a silent underestimate. LAC
prediction sets always keep the argmax label so a set is never empty.

## Nested cross-validation

`nested_cv_score` reports the outer-fold score of the entire fit → compile → simulate
procedure. Because compilation is nondeterministic on rounding-heavy models, report the
spread across folds, not a single point estimate.

## Reports

`build_report(...)` produces Markdown, JSON, LaTeX, PDF and ZIP outputs with an **FHE
configuration & limitations** section. Each diagnostic appears as an entry with status
`ok`, `failed` or `by_design`; the counts are exported as `diagnostic_failures` and
`diagnostics_not_applicable`. One broken diagnostic does not discard the rest of the report,
and "not applicable under FHE" is never conflated with "crashed".

`save(pdf=True)` requires `lualatex`; when it is absent the call raises with an actionable
message instead of silently shipping a Markdown-only "PDF report".

## Reference measurements

Development host, 120 rows × 4 features, seed 0 (`benchmarks/p5_explainability.json`):

| Model | Reference representation | Agreement | Accuracy float → sim | Mean abs probability Δ | ECE float → sim | Max bits | PBS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression, `n_bits=2` | raw | 0.9333 (8/120 flips) | 0.983 → 0.933 | 0.0648 | — | — | 0 |
| LogisticRegression, `n_bits=4` | raw | 1.0000 | 0.983 → 0.983 | 0.0147 | 0.0454 → 0.0499 | 12 | 0 |
| DecisionTree, `n_bits=2`, depth 3 | quantised inputs | 1.0000 | 0.933 → 0.933 | 0.0667 | 1.3e-16 → 0.0667 | 3 | 13 |
| Ridge, `n_bits=4` | raw | relative MAE 0.098 | MAE 0.146 → 0.297, R² 0.9955 → 0.9818 | — | — | 8 | 0 |

A 2-bit tree keeps its labels while its probabilities are quantised hard enough that
top-label ECE goes from ~0 to 0.067 — drift accuracy alone hides.

Typical diagnostic cost (120 rows, 4 features):

| Diagnostic | Setting | Seconds |
| :--- | :--- | ---: |
| Permutation importance | 4 features × 5 repeats | 6.46 |
| Partial dependence + ICE | 25 grid points | 11.09 |
| ALE | 4 features × 20 bins | 3.01 |
| Row-level occlusion | 5 rows × 4 features × 32 backgrounds | 4.21 |
| Sobol | `n_samples=128` (768 evaluations) | 2.31 |
| Morris | 128 trajectories (640 evaluations) | 1.65 |
| δ (local estimator) | 128 samples, 8 bootstrap resamples | 0.62 |
| Conformal LAC sets | 120 rows | 0.37 |
| Nested CV | 2 candidates × 2 inner × 2 outer (10 compiles) | 1.39 |
| Report build | fidelity + importance + PDP + ALE + local + Sobol + conformal | 32.89 |
| Save with `lualatex` PDF | Markdown + JSON + TeX + 2 PNG + ZIP + PDF | 0.87 |

Compilation stays negligible (0.046–0.168 s); the cost centre is the number of simulated
predictions.

## Limitations

- **Simulation is not encryption.** Numbers here come from `fhe="simulate"`. Use the
  verification gate ({doc}`compiling-and-verification`) to compare simulated and encrypted
  decisions.
- **No interaction effects** (2-D PDP/ALE, Sobol `S2`): the simulated-prediction cost is
  multiplicative and the pairwise question belongs to the search stage's structural choices.
- **No SHAP / KernelExplainer**: a surrogate over a quantised circuit adds a second
  approximation on top of the one being explained.
- **No encrypted explainability**: diagnostics run client-side on plaintext features; the
  server never sees them. A server-side explain endpoint would violate the client/server
  split.
- **Quantisation and PBS noise are not separable**: Concrete exposes no
  quantise-without-bootstrap build, so `simulate` folds both into one delta.
- **Tree fidelity references are already input-quantised**, so the tree row measures
  weight/output quantisation and PBS noise, not raw-feature snapping.
- **In-sample conformal coverage is not the guarantee**; the guarantee is marginal on
  exchangeable future draws.
- **No float path for a pure compiled ONNX session**; the fidelity report falls back to the
  quantised-clear reference and says so.
- No wall-clock latency claims: PBS *counts* are reported, timings belong to benchmarks.
