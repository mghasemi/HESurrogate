# Phase 5 — Development-time explainability, sensitivity and uncertainty

*What the stage is for, the decisions behind it, and the numbers a run on this host produced.*

Phase 5 answers a question the rest of the library deliberately refuses to: *what did
FHE do to this model?* Search (Phase 2) scores simulated candidates; packaging
(Phase 4) ships a circuit. Neither explains **why** a row is classified the way it is,
which features the quantised boundary listens to, or how wide an honest prediction
interval is once quantisation and PBS noise are in the loop.

Every diagnostic in `hesurrogate/explain/` therefore reads
`SplitFHEPipeline.predict_simulate`, never the plaintext model, and every result
records the mode that produced it.

---

## 1. What lives here

| Module | Public API | Answers |
| :--- | :--- | :--- |
| `predictor.py` | `SimulationPredictor`, `as_predictor`, `CLAIMS` | the single funnel from a diagnostic to a prediction; four modes (`float`, `clear`, `simulate`, `execute`) |
| `importance.py` | `permutation_importance`, `partial_dependence`, `local_explanations` | which features the circuit uses; how the response moves with one feature; per-row occlusion attributions |
| `ale.py` | `ale_curve`, `accumulated_local_effects` | local, bin-wise effect of a feature (not averaged away like PDP) |
| `sensitivity.py` | `sensitivity_indices` | Sobol `S1/ST`, Morris `mu_star/sigma`, moment-independent $\delta$ |
| `conformal.py` | `split_conformal_regression_interval`, `split_conformal_prediction_sets` | split-conformal intervals and LAC prediction sets on simulated outputs |
| `nested.py` | `nested_cv_score` | outer-fold score of the whole fit → compile → simulate procedure |
| `fidelity.py` | `fhe_fidelity_report`, `circuit_statistics` | float-vs-simulated agreement, MAE/RMSE shift, ECE drift, circuit counters |
| `report.py` | `build_report`, `ExplainabilityReport` | Markdown / JSON / LaTeX / PDF / ZIP report with an **FHE configuration & limitations** section |

`import hesurrogate.explain` pulls neither `concrete`, `torch`, `SALib` nor
`matplotlib`; a Tier-1 test enforces that in a subprocess.

---

## 2. Decisions

### 2.1 One funnel, four modes

Diagnostics accept a pipeline, a bundle or a predictor and immediately coerce it with
`as_predictor`. Nothing in the package calls `predict_clear` behind the user's back.
The modes and their exact claims:

| Mode | What it executes | Claim |
| :--- | :--- | :--- |
| `float` | the stored unquantised estimator | reference the circuit is compared against |
| `clear` | quantised graph, `fhe="disable"` | quantisation applied, nothing encrypted |
| `simulate` | quantised circuit, Virtual Library | quantisation + PBS noise, **not encryption** |
| `execute` | encrypted TFHE | the only encrypted claim; opt-in, needs keygen |

### 2.2 "Everything is unquantised in the clear" was wrong

Phase 1 documented `predict_clear` as "plaintext through the unquantised terminal
estimator". It is not: concrete-ml's `predict(fhe="disable")` executes the
**quantised** graph without FHE. Measured on this stack, a 2-bit logistic regression
gives `predict_clear == predict_simulate` on every row while the genuine float model
flips 8 of 120 labels.

Consequences, all now pinned by tests:

* `predict_clear` keeps its behaviour (the Phase 3 gate compares FHE noise, so it
  *wants* the same graph) but its docstring says what it does.
* `predict_float` / `predict_proba_float` run the stored float estimator.
* `float_representation(X)` reports which input representation that estimator was
  fitted on. concrete-ml is not uniform: linear/GLM estimators keep `sklearn_model`
  fitted on **raw** features, tree estimators quantise first and fit on the snapped
  values (`sklearn_model` is trained on `q_X` in `concrete/ml/sklearn/base.py`). The
  choice is decided by measurement — whichever representation reproduces
  `predict_clear` — and written into the fidelity report.

### 2.3 SALib δ is unusable on the pinned numpy

`SALib 1.5.1`'s `delta.analyze` calls `np.trapezoid`, which does not exist in the
pinned `numpy==1.26.4` (`AttributeError: module 'numpy' has no attribute
'trapezoid'`). Sobol and Morris work. δ is therefore computed locally from the same
estimator (Borgonovo 2007; Plischke, Borgonovo & Smith 2013, eqn 26) using
`np.trapezoid`/`np.trapz`, and a test pins SALib's failure so the local estimator is
revisited rather than kept by inertia once a numpy bump restores it.

### 2.4 Sensitivity samples the whole feature vector

A circuit consumes every feature, so SALib cannot be handed a 2-column slice. Callers
select which factors vary; the rest are held at their observed **median** — a
conditional analysis, stated in the docstring. Sampling bounds default to the observed
min/max, not a widened margin: draws outside the compiled inputset overflow the
quantised input.

### 2.5 Uncertainty that survives quantisation

Conformal calibration is residual-based on a held-out plaintext set; the point
prediction is the simulated circuit, so the width carries quantisation/PBS error.

$$
q = \operatorname{quantile}\!\left(|y - f_{\text{sim}}(x)|,\;
      \frac{\lceil (n+1)(1-\alpha)\rceil}{n}\right)
$$

When that level exceeds 1 (too few calibration rows to certify $\alpha$), the quantile
is `inf` and the interval is the whole line rather than a silent underestimate. LAC
prediction sets always keep the argmax label so a set is never empty (which can only
help coverage).

### 2.6 Failure is data, absence is a decision

Every diagnostic in a report is an entry with status `ok`, `failed` or `by_design`,
and the counts are exported as `diagnostic_failures` and `diagnostics_not_applicable`.
One broken diagnostic does not discard the rest of the report, and "not applicable
under FHE" is never conflated with "crashed".

---

## 3. Measured

Host: CPython 3.11.15, numpy 1.26.4, concrete-ml 1.9.0, 120 rows × 4 features,
seed 0. Source: `benchmarks/p5_explainability.json` (produced by
`benchmarks/p5_explainability.py`).

### 3.1 Fidelity (float vs simulated)

| Model | Reference representation | Agreement | Accuracy float → sim | Mean abs probability Δ | ECE float → sim | Max bits | PBS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression, `n_bits=2` | raw | 0.9333 (8/120 flips) | 0.983 → 0.933 | 0.0648 | — | — | 0 |
| LogisticRegression, `n_bits=4` | raw | 1.0000 | 0.983 → 0.983 | 0.0147 | 0.0454 → 0.0499 | 12 | 0 |
| DecisionTree, `n_bits=2`, depth 3 | quantised inputs | 1.0000 | 0.933 → 0.933 | 0.0667 | 1.3e-16 → 0.0667 | 3 | 13 |
| Ridge, `n_bits=4` | raw | relative MAE 0.098 | MAE 0.146 → 0.297, R² 0.9955 → 0.9818 | — | — | 8 | 0 |

Reading the tree row: labels survive a 2-bit tree, but the *probabilities* are
quantised hard enough that top-label ECE goes from ~0 to 0.067. That is exactly the
kind of drift accuracy alone hides.

### 3.2 Diagnostic cost

| Diagnostic | Setting | Seconds |
| :--- | :--- | ---: |
| Permutation importance | 4 features × 5 repeats, 120 rows | 6.46 |
| Partial dependence + ICE | 25 grid points, 120 rows | 11.09 |
| ALE | 4 features × 20 bins | 3.01 |
| Row-level occlusion | 5 rows × 4 features × 32 backgrounds | 4.21 |
| Sobol | `n_samples=128`, 4 features (768 evaluations) | 2.31 |
| Morris | 128 trajectories (640 evaluations) | 1.65 |
| δ (local estimator) | 128 samples, 8 bootstrap resamples | 0.62 |
| Conformal LAC sets | 120 rows | 0.37 |
| Nested CV | 2 candidates × 2 inner × 2 outer (10 compilations) | 1.39 |
| Report build | fidelity + importance + PDP + ALE + local + Sobol + conformal | 32.89 |
| Save with `lualatex` PDF | Markdown + JSON + TeX + 2 PNG + ZIP + PDF | 0.87 |

Compilation stays negligible (0.046–0.168 s). The cost centre is the number of
*simulated predictions*: every diagnostic evaluates the circuit once per query row, and
the Virtual Library is not free. Partial dependence at 25 grid points is the most
expensive single diagnostic (25 × 120 simulated predictions).

### 3.3 Conformal calibration

| Task | α | $n$ | Level | Threshold / half-width | In-sample coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ridge intervals | 0.10 | 120 | 0.9083 | 0.6136 | 0.9167 |
| LAC sets | 0.10 | 60 | 0.9167 | 0.3306 | 0.9333 |

### 3.4 Circuit counters and key sizes (tree, `n_bits=2`, depth 3)

| Counter | Value |
| :--- | ---: |
| `programmable_bootstrap_count` | 13 |
| `maximum_integer_bit_width` | 3 |
| `complexity` | 7.09e8 |
| secret / keyswitch / bootstrap key size | 40 KB / 62.5 MB / 248 MB |

These come from the **compiled** `concrete.fhe.Circuit` (`circuit.statistics`); the
traced op-graph has no PBS node at all.

---

## 4. Deliberate non-goals

* **Interaction effects.** No 2-D PDP, ALE or Sobol `S2`: each costs a grid of
  simulated predictions, and the pairwise question is better answered by the search
  stage's structural choices.
* **SHAP / KernelExplainer.** A model-agnostic surrogate over a quantised circuit adds
  a second approximation on top of the one being explained.
* **Encrypted explainability.** Diagnostics run client-side on plaintext features;
  the server never sees them. A server-side `explain` endpoint would violate the split.
* **Separating quantisation from PBS noise.** Concrete exposes no
  quantise-without-bootstrap build, so `simulate` folds both into one delta.
* **Wall-clock latency.** PBS *counts* are reported; timings belong to a benchmark,
  not a docstring.
* **Explainability for estimators with no float path** (a compiled ONNX session): the
  fidelity report falls back to the quantised-clear reference and says so.

---

## 5. Honest gaps

1. **Simulation is not encryption.** Every number here is `fhe="simulate"`. The Phase 3
   gate is what compares simulated against encrypted decisions.
2. **The tree reference is already input-quantised.** concrete-ml fits tree estimators
   on quantised inputs, so the tree fidelity row measures weight/output quantisation
   and PBS noise — not the cost of snapping raw features.
3. **In-sample conformal coverage is not the guarantee.** The reported coverage is
   computed on the calibration rows; the guarantee is marginal on exchangeable future
   draws.
4. **Sensitivity is conditional when features are selected.** Unselected features are
   pinned at their median, which is a different question from the full-variance Sobol
   indices over an unconstrained input space.
5. **The PDF path needs TeX.** `save(pdf=True)` raises with an actionable message when
   `lualatex` is absent instead of silently shipping a Markdown-only "PDF report".
6. **`float_representation` is measured per reference set.** On a degenerate sample
   where both representations give identical predictions, it defaults to `raw
   features`; the fidelity report records the label so a reader can see which reference
   was used.
