# Migrating a SKSurrogate task to HESurrogate

HESurrogate is not a rewrite of SKSurrogate; it *depends* on it. The search machinery,
schema-v2 manifests, audit bundles and CV plumbing are the same code. What changes is the
estimator at the end of the pipeline — and, with it, what "the model" even means.

This page maps a working SKSurrogate task onto the FHE version, then lists the parts that do
not migrate and where they go instead.

## What stays exactly the same

* **`ExperimentManifest`, `build_manifest`, `sha256_file`** — imported straight from
  `SKSurrogate.manifest`; HESurrogate adds a `configuration.fhe` block, it does not fork the
  schema.
* **The surrogate search loop** — `FHESurrogateSearch` subclasses `SKSurrogate`'s
  `SurrogateSearch`: same GPR/KRR/SVR surrogate, same acquisition solver, same stopping
  rules, same audit schema.
* **`EOA` / `AML`** — unchanged classes; HESurrogate's `FHEAML` wraps `AML` and adds a
  structural screen so evolution cannot produce a pipeline the FHE boundary would reject.
* **Your data plumbing, CV splitters, metrics.**

## Concept map

| SKSurrogate | HESurrogate | What actually changes |
| :--- | :--- | :--- |
| `Pipeline([...])` ending in your estimator | `SplitFHEPipeline([...])` ending in an FHE estimator | `pipeline[:-1]` is the client, `pipeline[-1]` is the circuit; the boundary is validated, not assumed |
| `SurrogateRandomCV` / `SurrogateSearch` | `FHESurrogateSearch` | the space gains `fhe_n_bits`, `fhe_rounding_bits`, `fhe_error_mode`, `fhe_error_rate`; each fold **compiles** and scores with `fhe="simulate"` |
| `AML` / `EOA` | `FHEAML` | structures are screened for boundary violations before they are scored |
| any sklearn estimator | `hesurrogate.adapters.get_fhe_estimator("...")` | the 20-estimator catalogue, plus the torch/Brevitas/ONNX adapters |
| `model.fit(...); model.predict(X)` | `pipeline.fit(...); pipeline.compile(X); pipeline.predict_simulate(X)` | there are now three claims: `predict_clear`, `predict_simulate`, `predict_fhe` — `predict` is plaintext by default and never inferred |
| `ModelBundle` / `save_bundle` / `load_bundle` | `HEModelBundle` / `save_he_bundle` / `load_he_bundle` | a directory of `client.zip` + `server.zip` + preprocessor + manifest, not a single file; the circuit is architecture-bound |
| `ModelRegistry` promotion | `HEModelRegistry` promotion | **blocked** across architectures (the circuit is machine code), with an explicit re-compilation hook |
| `check_bundle_quality` | `verify_he_bundle` + the verification gate ({doc}`guides/compiling-and-verification`) | checksums, architecture, and plaintext-vs-simulated-vs-encrypted decisions over two keygens |
| `InferenceMonitor`, `drift_report` (server side) | client SDK hooks (`HEModelClient.on_request` / `on_response`) | the server has no plaintext, so monitoring moves to the side that sees it |
| `RetrainingJob` | the optimisation plane | retraining is plaintext; it produces a new bundle, it does not run next to a circuit |
| `StackingEstimator` / `build_ensemble` | compile one ensemble into one circuit (e.g. `RandomForestClassifier`) | heterogeneous stacking needs plaintext member outputs, which the split forbids |
| `serve` / `serve_forecast` | `hesurrogate.runtime` + repeated client requests | each request is one encrypted evaluation; recursive forecasting is refused by design |

## Porting a task in six steps

```python
# 1. Keep the client-side preprocessing you already have.
from sklearn.preprocessing import StandardScaler

# 2. Replace the terminal estimator with an FHE one from the catalogue.
from hesurrogate.adapters import get_fhe_estimator
estimator = get_fhe_estimator("RandomForestClassifier", n_bits=4, n_estimators=10, max_depth=3)

# 3. Split the pipeline at the boundary (this is the only structural change).
from hesurrogate.core.split import SplitFHEPipeline
pipeline = SplitFHEPipeline([("scaler", StandardScaler()), ("estimator", estimator)])
pipeline.fit(X_train, y_train)

# 4. Compile on a representative inputset, then verify against plaintext AND simulation.
from hesurrogate.compiler.stage import FHECompilerStage
stage = FHECompilerStage()
result = stage.run(pipeline, X_train, X_holdout, reference=X_holdout, compare_encrypted=True, repeats=2)
assert result.passed

# 5. Package the two halves.
from hesurrogate.bundle import HEModelBundle
path = HEModelBundle(pipeline=pipeline, task_name="my-task", stage=result).save("my-task.hebundle")

# 6. Or let the search choose the budget instead of picking it by hand.
from hesurrogate.core.evaluation import FHEScoringPipeline
from hesurrogate.core.search import FHESurrogateSearch
search = FHESurrogateSearch(
    estimator=FHEScoringPipeline(pipeline),
    max_evals=40, min_evals=20, cv=5, random_state=0,
    task_name="my-task", checkpoint_dir="/tmp/my-task-ckpt",   # see the trap below
)
search.fit(X_train, y_train)
winner = search.best_estimator_.pipeline_      # fitted AND compiled
```

`to_split_pipeline(fitted, X)` is the bridge when a plain `sklearn.pipeline.Pipeline`
already exists: it reuses the fitted steps without refitting and refuses a structure the
boundary cannot accept.

## What does not migrate, and why that is not a regression

Four SKSurrogate workflows have no server-side counterpart, by design:

1. **Live drift monitoring.** The server sees ciphertexts; there is nothing to monitor. Input
   drift is logged client-side, before encryption.
2. **Row-level explanations.** Permutation importance, PDP and ALE evaluate a model on
   plaintext features. They exist in `hesurrogate.explain`, on the development side, against
   the **simulated** circuit — which is the model that actually answers.
3. **Encrypted retraining.** Training is plaintext by construction. Retraining runs in the
   optimisation plane and ships a new bundle.
4. **Heterogeneous stacking and recursive encrypted forecasting.** Mixed voting needs
   plaintext member outputs; recursive forecasting multiplies PBS latency per horizon step
   and accumulates rounding error no per-step gate can see.

`GET /api/policy` returns this list as data, so an operator can tell "not implemented" from
"refused on purpose" without reading the source.

## The endpoint map

The API keeps SKSurrogate's *shape* — `/api/<domain>/<task>/…`, jobs as the unit of long
work, one error envelope — but not its names, because the FHE boundary changes what a route
can accept. The canonical list is the OpenAPI document the control plane serves
(`/docs`, `/openapi.json`); this is the translation table for a port.

| SKSurrogate | HESurrogate | Why it changed |
| :--- | :--- | :--- |
| `POST /api/predict/{task}` (features in) | `POST /api/inference/{task}/{ref}/predict-fhe` | **No plaintext predict exists.** The body is serialized ciphertexts plus a key; the ref may be a lifecycle alias. |
| client downloads the model bundle | `GET /api/models/{task}/{ref}/client-specs` | The client gets `client.zip` + preprocessor + manifest, never `server.zip`. |
| — | `POST /api/keys/{task}/{ref}`, `GET/DELETE /api/keys…` | New: public evaluation keys, bound to (user, task, version) and capped. |
| `POST /api/training/{task}/start` | `POST /api/experiments/{task}/run` | The search is FHE-aware: `n_bits`, rounding bits, bit-width budget, compile-per-fold. |
| — | `POST /api/bundles/{task}/{version}/compile` | New: calibration → compile → verify → package, as a job. |
| `GET /api/registry/{task}/…`, `POST …/promote` | same paths, architecture-gated | Promotion **blocks** a cross-`os`/`arch`/`device` move instead of warning. |
| monitoring / `quality_gates` on live traffic | `POST /api/gates/{task}/{version}/evaluate` | Gates run on a partition, before promotion; live monitoring is a client-side hook. |
| `POST /api/explain/{task}` (fitted model) | `POST /api/explain/{task}/{version}/{global,sensitivity}` | Explanations evaluate the **simulated circuit**, against a named record. |
| `GET /api/experiments` (dashboard) | kept by `api/routers/legacy.py` | The Phase-6 dashboard surface still answers; the domain route is `…/{task}/run`. |
| — | `POST /api/datasets/{task}/compare`, `…/linkage`, `GET …/cohort-report` | New: plaintext multi-dataset cohort EDA, linkage diagnostics and report exports; no SKSurrogate counterpart. |
| — | `POST/GET /api/federation/{task}/imports…`, `POST /api/federation/{task}/aggregate`, `GET …/aggregations[/{id}]` | New: restricted `.modelcard` model exchange and plaintext aggregation with optional one-shot Gaussian DP; compile the draft through the existing bundle route with `federation_aggregation=<id>`. |

## What the migration costs

* **Bit width is now a search dimension, not a detail.** A model that scored best in
  plaintext can fail to compile, or compile into a circuit whose simulated accuracy is
  several points lower. The search scores the compiled circuit for exactly this reason.
* **Compilation is in the loop.** Compile-per-fold is cheap for small circuits (tens of
  milliseconds) and not for large ones; budget accordingly, and remember that compilation
  must happen in a process's main thread.
* **One row per encrypted evaluation** in the split runtime: batch size becomes a client-side
  loop, and latency scales with rows.
* **Quantisation loss is measurable and must be reported.** `predict_float` is the genuine
  unquantised reference for sklearn estimators; for a Brevitas model there is no
  unquantised twin, so the reference is the trained module and the loss appears only between
  `clear` and `simulate`.

## Four surprises that cost real debugging time

1. **`max_evals` is a total budget and progress is checkpointed.** With no `checkpoint_dir`,
   `<task_name>.pkl` lands in the current directory; a second run of the same task resumes it,
   finds the budget spent, and returns in 0.00 s with `best_score_ = -inf` and an unfitted
   placeholder as `best_estimator_`. Always pass a scratch `checkpoint_dir`.
2. **`rounding_threshold_bits={"method": "approximate"}` makes the compiled circuit
   non-deterministic.** One fitted model compiled three times gave simulated accuracies
   0.823 / 0.817 / 0.829 (labels matching the clear graph: 144 / 145 / 151). Compare
   *decisions* with a tolerance and repeat the compile when a gap matters; never read a
   one-point difference as a ranking.
3. **The bundle's `server.zip` is MLIR.** It re-compiles when a Rust consumer loads it, which
   is what makes it portable — and it means a native (`via_mlir=False`) export cannot be
   imported by the Rust crate at all.
4. **Not every FHE estimator can be bundled yet.** sklearn estimators round-trip through
   `HEModelBundle` (verified: plaintext predictions identical, recompiled circuit reproduces
   the simulated ones), but the Brevitas QAT adapter's trained module and its compiled
   `QuantizedModule` are not `cloudpickle`-able on this pin. Notebook 02 prints the three
   failing members rather than shipping a bundle whose reload would change behaviour.

## Where to go next

* [Architecture and invariants](architecture.md) — the rules every module docstring assumes.
* [Deploying an FHE model](deployment.md) — artifacts, keys, routes, gates.
* `notebooks/01_fhe_tabular_classification.ipynb` — the whole path on a real dataset.
* `notebooks/02_brevitas_qat_surrogate.ipynb` — the bit-width/PBS trade-off.
* `notebooks/03_fhe_explainability_and_fidelity.ipynb` — what the circuit changed, measured.
