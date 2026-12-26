# The Honest FHE Benchmark — Pre-Registered Protocol (v1.0.1)

**Status:** FROZEN before any benchmark measurement (v1.0.1 is a pre-measurement protocol
clarification logged in the [Deviations](#11-deviations-log) log; no data were generated
under v1.0.0).
**Protocol version:** `1.0.1` · **Frozen:** 2026-12-26
**Protocol SHA-256 (canonical JSON):** `9d8c55eb3f3e71d2a3ed09828d234482b167e083db17fdd5cc5454aa429036d1`
**Machine-readable source of truth:** `benchmarks/honest_benchmark.py` (this document describes it;
where they disagree, the script's pinned fingerprints catch the drift).

Reproduce the frozen protocol with one command from the repository root:

```bash
env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --protocol --compact
# validate datasets, splits, fingerprints and installed pins:
env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --check
```

`--protocol` prints `{"protocol_sha256": ..., "protocol": {...}}`. `--check` exits non-zero on
any fingerprint or environment-pin mismatch. This document and the pinned `protocol_sha256` /
dataset / split hashes in the script are amended only through the append-only
[Deviations](#11-deviations-log) log below.

---

## 1. Question and hypotheses

FHE-aware AutoML searches models **while scoring their quantised, compiled circuits**
(`fhe="simulate"`, circuit-profile budgets). The naive alternative searches in plaintext with
the same families of model and hyperparameters, then quantises and compiles the winner
post-hoc. Does FHE-aware search actually help once both arms are pinned to the same data
splits, model families, search budget and metric?

- **H1 (accuracy under equal budget).** On the sealed held-out split, the HESurrogate arm's
  finalist has a higher primary metric than the Baseline arm's finalist on average across the
  eight datasets.
- **H2 (frontier dominance).** On the development-CV Pareto frontier over (primary metric,
  circuit cost), the HESurrogate arm produces non-dominated points that the post-hoc
  quantisation sweep of the baseline finalist cannot match.
- **H3 (simulation–execution fidelity).** For finalists that can be executed encrypted under
  the memory guard, `fhe="simulate"` and `fhe="execute"` agree on classification decisions
  and stay within a small tolerance for regression outputs and probabilities.

We will report the benchmark even when H1, H2 or H3 fail. Negative results are results.

## 2. Scope and non-goals

**In scope:** tabular classification and regression on eight frozen numeric datasets; linear,
tree, forest and gradient-boosted models from the HESurrogate FHE catalogue; equal-budget
plaintext-vs-FHE-aware search; simulation-to-execution divergence; circuit cost and real
encrypted latency on small execution subsets.

**Non-goals (not part of this pre-registration):** deep neural networks / Brevitas QAT
adapters, categorical feature encoders, image or text data, federated aggregation, DP,
multi-party serving, hyperparameter search beyond the listed model families, wall-clock
budget comparisons (hardware-dependent; reported as an outcome, never a budget).

`FHEAML` structural screening is **not** a third arm: its inner scores are plaintext by
construction. The head-to-head arm is `FHESurrogateSearch` over the registered model families;
`FHEAML`'s structural rules are reflected in the frozen FHE parameter space
(`max_depth × n_estimators ≤ 32`, mutually exclusive error knobs).

## 3. Datasets (8: 4 classification + 4 regression)

All datasets are generated **offline and deterministically** from scikit-learn 1.5.0; no
network download is needed. Listed order is frozen and defines the seeds.

| # | Dataset | Task | n | d | Classes / target range | Origin |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- |
| 0 | `breast_cancer` | classification | 569 | 30 | 2 classes (212/357) | UCI breast cancer Wisconsin (§`load_breast_cancer`) |
| 1 | `wine` | classification | 178 | 13 | 3 classes (59/71/48) | UCI wine (§`load_wine`) |
| 2 | `iris` | classification | 150 | 4 | 3 classes (50/50/50) | UCI iris (§`load_iris`) |
| 3 | `synthetic_binary` | classification | 600 | 14 | 2 classes (476/124) | `make_classification(n_informative=8, n_redundant=2, weights=[0.8, 0.2], flip_y=0.03, class_sep=1.3, random_state=20260101)` |
| 4 | `diabetes` | regression | 442 | 10 | 25.0 – 346.0 | UCI diabetes (§`load_diabetes`) |
| 5 | `friedman1` | regression | 600 | 10 | 0.26 – 26.56 | `make_friedman1(n_features=10, noise=1.0, random_state=20260101)` |
| 6 | `friedman2` | regression | 600 | 4 | 3.09 – 1678.29 | `make_friedman2(noise=0.0, random_state=20260101)` — large target scale stress test |
| 7 | `synthetic_linear` | regression | 600 | 8 | −416.59 – 382.24 | `make_regression(n_features=8, n_informative=5, noise=5.0, random_state=20260101)` |

Design rationale: binary and multiclass classification with balanced and imbalanced classes,
low- and high-dimensional features; regression spanning a real small dataset, additive and
rational nonlinear targets, a large-magnitude target (output-quantisation stress) and a noisy
linear target. All targets are used as-is (no target transform); features are float64.

## 4. Splits, seeds, and leakage control

- **Per-dataset hold-out split:** `train_test_split(indices, test_size=0.30, random_state=split_seed, stratify=y)` for classification and without stratify for regression; both index arrays are sorted ascending. Development partition = train indices, **sealed test** = test indices. 70 % / 30 %.
- **Seeds** (`i` = frozen dataset index 0–7): `split_seed = 20260101 + 10·i`; `cv_seed = split_seed + 1`; `search_seed = split_seed + 2`; `estimator_random_state = split_seed + 3`. `MASTER_SEED = 20260101`; the bootstrap seed is `20261101`.
- **Cross-validation inside search:** 3 folds on the development partition — `StratifiedKFold` for classification, `KFold` for regression, shuffling with `cv_seed`.
- **Boundary:** client preprocessor is fixed to `StandardScaler` fitted **on the training partition only** (per fold during CV; full development split for the finalist refit). The circuit calibration inputset is always the training fold / development split, never validation or test rows.
- **Sealed test:** used once per arm finalist for the finalist table, and for the fixed five-row execution subset `sorted(test_idx)[:5]`. Search and model selection never see test rows.

## 5. Arms and equal-budget definition

Both arms receive **identical** splits, folds, primary metric, model families and search
budget. The only intended difference is **when** FHE enters the loop.

### 5.1 Model families (identical for both arms)

Pipeline: `SplitFHEPipeline([("scaler", StandardScaler()), ("estimator", <family>)])`.
Stochastic estimators use `random_state = split_seed + 3`; XGBoost uses `n_jobs = 1`;
LogisticRegression `max_iter = 300`.

| Task | Family | Searched hyperparameters | Fixed |
| :--- | :--- | :--- | :--- |
| classification | `LogisticRegression` | `C` log-uniform [1e-3, 1e2] | `max_iter=300` |
| classification | `DecisionTreeClassifier` | `max_depth` int [1, 6] | — |
| classification | `RandomForestClassifier` | `max_depth` int [1, 4], `n_estimators` int [2, 8] | — |
| classification | `XGBClassifier` | `max_depth` int [1, 4], `n_estimators` int [2, 8], `learning_rate` log-uniform [0.05, 0.3] | `n_jobs=1` |
| regression | `Ridge` | `alpha` log-uniform [1e-3, 1e2] | — |
| regression | `DecisionTreeRegressor` | `max_depth` int [1, 6] | — |
| regression | `RandomForestRegressor` | `max_depth` int [1, 4], `n_estimators` int [2, 8] | — |
| regression | `XGBRegressor` | `max_depth` int [1, 4], `n_estimators` int [2, 8], `learning_rate` log-uniform [0.05, 0.3] | `n_jobs=1` |

### 5.2 Arms

- **Baseline Arm — plaintext AutoML → post-hoc quantisation/compilation.**
  One plaintext `SKSurrogate.structsearch.SurrogateRandomCV` chain per model family
  (5 trials each, `min_evals = 5`, pooled to 20 trials per dataset) scores plaintext CV
  (no compilation during search) over the model-family space above with the dataset primary
  metric. The best plaintext candidate is refitted on the full development split and then
  quantised/compiled **post-hoc** with fixed `n_bits = 4`, Concrete ML default PBS error
  (`p_error` unset), no `rounding_threshold_bits`, and **no retries** — a compile failure is
  a recorded result. For the frontier only, the selected plaintext pipeline is additionally
  compiled at each `n_bits ∈ {2, 3, 4, 5, 6, 8}` (fixed post-hoc sweep; the primary endpoint
  remains `n_bits = 4`).
- **HESurrogate Arm — simulation-scored, circuit-profile-aware search.**
  One `hesurrogate.core.search.FHESurrogateSearch` chain per model family (5 trials each,
  `min_evals = 5`, pooled to 20 trials per dataset) wraps each candidate in
  `FHEScoringPipeline(simulate=True)` (compiled on the training fold, scored by
  `fhe="simulate"` with budgets via `FHEObjective`). Search knobs: `n_bits` int [2, 8],
  `p_error` log-uniform [1e-4, 1e-1], error knob fixed to `p_error` (Concrete ignores
  `global_p_error` in simulation), `rounding_threshold_bits = None` (not supported by the
  sklearn catalogue), structural forbidden rules from `FHEParameterSpace(comparison_budget=32)`
  (`p_error` / `global_p_error` mutual exclusion; `max_depth × n_estimators ≤ 32`).
  Search budget: `max_bit_width = 24`, `max_bootstrap_count = 128`, `max_latency_ms = None`,
  `require_compiled = True`, `FHEPenalty` rejection score. The best under-budget candidate is
  refitted on the full development split and compiled with its selected knobs twice
  (`compile_repeats = 2`) to report compile-time simulation dispersion.

### 5.3 What "equal budget" means

`equal_budget = {"search_trials_per_dataset_arm": 20, "trials_per_family": 5,
"cv_folds": 3, "model_families_per_task": 4, "primary_metric_per_task": {...},
"splits": identical, "cv_splits": identical, "wall_clock_budget": null}`.

- Same optimizer trial count: one chain per registered model family with `max_iter = 5`,
  `min_evals = 5` (4 families pooled = 20 candidate configurations × 3 folds = 60 fits per
  dataset and arm; every candidate in the HESurrogate arm also compiles its fold circuit).
- Same registered model families and hyperparameter domains; the HESurrogate arm additionally samples FHE knobs; the baseline arm fixes quantisation post-hoc (`n_bits = 4`).
- **No wall-clock budget**: compilation time is hardware-dependent and reported as an outcome. The extra post-hoc sweep compiles (6 per baseline dataset) are evaluation points on the frontier, not search budget.

## 6. Metrics and endpoints

- **Primary metric (sealed test, finalists):** `balanced_accuracy` (classification),
  `R²` (regression). Computed from the finalist's **`fhe="simulate"`** predictions of the
  compiled model on the sealed test split — both arms therefore include quantisation effects.
- **Secondary metrics:** `accuracy` (classification), positive `MAE` (regression); `clear`
  (quantised graph, FHE disabled) and `float` reference where available; quantisation loss
  (float → clear → simulate).
- **Circuit cost (finalists):** `max_integer_bit_width`, `programmable_bootstrap_count`,
  `key_switch_count`, traced op counts, `size_of_inputs_bytes` / `size_of_outputs_bytes` /
  `size_of_bootstrap_keys_bytes` / `size_of_keyswitch_keys_bytes` from the compiled circuit
  (`hesurrogate.core.objective.circuit_profile`); compile time; compile-time simulation
  dispersion over the two finalist compiles; measured keygen time, evaluation-key bytes,
  ciphertext bytes per row and per-row encrypt / evaluate / decrypt latency from a real
  client-server round trip.
- **Simulation-to-execution divergence:** `fhe="simulate"` vs `fhe="execute"` on
  `sorted(test_idx)[:5]` rows, **two independent keygens** per finalist where the memory guard
  allows: classification label agreement (simulate vs execute; also clear vs execute), maximum
  absolute probability difference when `predict_proba` is available, and for regression the
  maximum absolute / relative target difference. A keygen above the 7 GB memory guard or any
  abort is recorded as an execution failure, not retried beyond the two registered keygens.
- **Failures:** compile failures, overflow rejections, simulation failures, keygen/OOM
  failures and missing outputs are recorded as failed rows with the error string; never
  dropped or silently imputed.

## 7. Pareto frontier

For each dataset and arm, the frontier is defined on **development-CV** scores recorded during
search (no test leakage). For each metric pair the non-dominated set is computed, where A
dominates B iff A ≥ B on both objectives and strictly > on at least one:

| Pair | x-axis cost | y-axis |
| :--- | :--- | :--- |
| accuracy vs latency | `latency_ms_proxy` (simulated wall clock per row — **never** encrypted latency) | development-CV primary metric |
| accuracy vs bit width | `max_integer_bit_width` | development-CV primary metric |
| accuracy vs bootstraps | `programmable_bootstrap_count` | development-CV primary metric |
| accuracy vs key material | `serialized_key_material_bytes_proxy = size_of_bootstrap_keys_bytes + size_of_keyswitch_keys_bytes` (circuit metadata, not a keygen measurement) | development-CV primary metric |

Frontier points are the HESurrogate search trials that compiled (every fold) plus the baseline
post-hoc sweep over its selected plaintext pipeline at `n_bits ∈ {2,3,4,5,6,8}`. The public
report publishes all trial rows (successes and failures), the non-dominated sets, and the
finalist table (sealed-test metrics + measured compile/keygen/latency/evaluation-key sizes).
All numbers state which mode produced them: `float`, `clear`, `simulate` or `execute`.

## 8. Statistical analysis and decision rule

- Unit of analysis: dataset (n = 8), paired by identical split and seeds.
- Per-dataset difference: Δ = primary metric (HESurrogate finalist − Baseline finalist).
- Pooled descriptive statistics: mean, median, win/tie/loss count (Δ > 0 win, Δ < 0 loss,
  Δ = 0 tie), plus a per-task breakdown (4 classification, 4 regression).
- Uncertainty: 10,000-sample percentile bootstrap 95 % CI over the eight paired Δ values,
  seed 20261101, reported as descriptive. **No formal significance claims** (n = 8, no
  multiplicity correction); all per-dataset numbers are published so readers can re-analyse.
- **Decision rule for H1:** HESurrogate is reported as superior on the primary endpoint only
  if the bootstrap 95 % CI for the mean paired Δ lies strictly above 0; otherwise the
  conclusion is "no evidence of superiority" and negative results are published.
- Failed finalists are reported as failures; pooled statistics use scored datasets and always
  disclose `n_failures`.

## 9. Reproducibility and artifact plan

**Environment pins** (verified by `--check`): CPython 3.11.15, `concrete-ml 1.9.0`,
`concrete-python 2.10.0`, `numpy 1.26.4`, `scikit-learn 1.5.0`, `pandas 2.0.3`,
`xgboost 1.6.2`, `torch 2.3.1+cpu`, `SKSurrogate 0.8.2`, `linux/amd64`.

- **G2.1 (this document):** `benchmarks/DESIGN.md` + `benchmarks/honest_benchmark.py`
  (`--protocol`, `--check`); fast test `tests/test_honest_benchmark_protocol.py` pins the
  protocol hash, dataset/split fingerprints and equal-budget fields.
- **G2.2 (measurement, to come):** `benchmarks/honest_benchmark.py --run` writes
  `benchmarks/honest_benchmark.json` + regenerated `.md`; public report under `docs/`.
- **G2.3 (archive, to come):** raw run tables, scripts, environment manifests and notebook on
  Zenodo with a citable DOI.

**Frozen dataset and split fingerprints** (`data_sha256` = SHA-256 of dataset name, canonical
float64 feature bytes and canonical target bytes; `split_sha256` = SHA-256 of dataset name and
canonical little-endian int64 train/test index bytes):

| Dataset | `data_sha256` | `split_sha256` |
| :--- | :--- | :--- |
| `breast_cancer` | `bd8e8a4b04893985b870419bceccba58e1233c64013d34485306741c84e2684d` | `44078307bbd49f2172ddd46e47a6b135b67b3e33e47594c71ffc8bbbca63df21` |
| `wine` | `7e1b922605516256ddff86fd4add4f2fd7d2587d8eabaf043f306ebbf3fc1dd1` | `c1a44c8428d6a38fdf290db40e23f14371835f9bb85724d0ddb812625f5a9823` |
| `iris` | `f0b2e84a43719c5bb5091472ea5038bdf77676398f7ef6e113f17ce40b2c5bcd` | `8d69a53e1d6916c63f99ec454133032afbae85fcca81d1055ebe6c57e5ddb3b8` |
| `synthetic_binary` | `805855257d4b26c9c9d432fc6ecde56676d180735ab994f440c3bbc2ae9fea9e` | `f2ebdd1e26e8c65502eac7ad40cc857db98a7abd3af30c43ebaa18d2e0046eed` |
| `diabetes` | `88ab7dd5bc13287a3425c840f08a9bd75194e46f74989faaad9c7346e879fc1d` | `b4606fc3851c705b3ed70235dedc4cc2d95650f772197c468b411401ad2ceda1` |
| `friedman1` | `29fb88b4ce6d0a962578d09af5618f042fbc810040ea5e172a2d517dd76a0ab9` | `bfbef9b02807d28d667b4688f83039005ed5bf8eb6cbef282de34eae717d7844` |
| `friedman2` | `4ed05730aee60984b54f1cd04360dbc8b568405424154833fe72ea483a3b4f40` | `e244eb2699f7017e6cb02dba126d5306ae7fbd0aa3ce7d572c5d3ea7b7a6160a` |
| `synthetic_linear` | `5c2c4063a484c6d8f3a0f3afc934b557b33b051eda225162063ca3c3c6a2c2f5` | `a6dcefcce32a8e061793a57000f9853dcc5363b8711b8e9097531837a447f0cc` |

## 10. Threats to validity and known limitations

- **Compilation is not deterministic.** Concrete's compiler draws fresh randomness; measured on
  this stack, one fitted approximately-rounded QAT model compiled three times gave simulated
  accuracies 0.789 / 0.840 / 0.834. Simulation scores therefore have compile noise: the
  protocol budgets a single compile per search candidate and reports the two-compile dispersion
  of each finalist. A one-point difference is not a proven ranking.
- **Simulation is not encryption.** `fhe="simulate"` replays the compiled circuit in a virtual
  library; it exposes quantisation loss and PBS noise but is a different claim from encrypted
  execution, which is measured separately on 5 rows and 2 keygens.
- **Encrypted execution coverage is partial by design.** Keygen cost is bit-width-dominated
  for MLPs (21 GB at 4 bits in an earlier measurement) and the host has limited memory; the
  7 GB guard records infeasible finalists honestly rather than swapping/dying. Keygen during
  search is never performed; only finalists are executed.
- **Small datasets and n = 8.** Statistical power is low; the benchmark is descriptive. No
  significance claims are made.
- **Single machine, single platform.** `linux/amd64`, pinned CPU stack, `n_jobs=1` for
  XGBoost and search; timings are not portable hardware-independent budgets.
- **Hyperparameter space is modest** (4 families per task, three FHE knobs for HESurrogate);
  conclusions do not extrapolate to neural networks or the Brevitas/ONNX adapters.
- **Baseline quantisation is the standard post-hoc default (`n_bits = 4`)**; other post-hoc
  settings appear only in the frontier sweep, and a baseline compile failure at `n_bits = 4`
  is reported rather than rescued by retries.

## 11. Deviations log

Append-only. Any change after 2026-12-26 gets a dated entry with rationale; affected runs are
rerun and both the preregistered and deviated results reported.

- None as of 2026-12-26 (v1.0.0 frozen).
- **2026-12-26 — v1.0.1 (pre-measurement clarification, no data generated under v1.0.0).**
  SKSurrogate's `SurrogateRandomCV` optimises a single estimator instance per chain and cannot
  vary the estimator class within one chain. To cover all four registered model families
  within the frozen 20-trial budget, each family now gets its own 5-trial chain
  (`max_iter = 5`, `min_evals = 5`, pooled = 20 trials × 3 folds per dataset and arm) in
  both arms. No dataset, split, seed, model space, metric, FHE budget or endpoint changed.
  `protocol_sha256` updated to
  `9d8c55eb3f3e71d2a3ed09828d234482b167e083db17fdd5cc5454aa429036d1`.
