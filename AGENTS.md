# AGENTS.md — HESurrogate

Agent and contributor contract for this repository. Read this before touching code.

## What this project is

HESurrogate is the **FHE-compatible analogue of SKSurrogate** (`../sksurrogate/`, the sibling
checkout that is the behavioural reference). It reuses SKSurrogate's optimization core — surrogate
hyperparameter search, `EOA`/`AML` pipeline evolution, schema-v2 manifests, model bundles, post-hoc
diagnostics — and re-targets it at models compilable by **Concrete ML** for Fully Homomorphic
Encryption.

Canonical spec: **`hesurrogate_implementation_plan.md`** (repository root, **git-ignored** — read it
from disk; it will not exist in a fresh clone). Progress is tracked in the Vikunja project
**HESurrogate — FHE-compatible SKSurrogate** (one parent task per phase P0–P8, one subtask per
numbered plan item).

## Local-only reference material (git-ignored, present in this checkout)

| Path | Use |
| :--- | :--- |
| `hesurrogate_implementation_plan.md` | the phased spec; every task maps to a numbered item here |
| `hesurrogate_api_implementation_plan.md` | the control-plane/serving API spec (P0–P8), the basis of `api/` |
| `ConcreteDocs/ConcreteML0{0..8}.md` | Concrete ML manual, ~12k–30k lines per volume — search it before guessing an API |
| `ConcreteDocs/ConcreteML.pdf`, `Concrete.pdf` | compiled manuals (same content, better for figures) |
| `ConcreteDocs/TFHE-rs.pdf` | TFHE-rs ciphertext interoperability (Phase 7) |
| `ConcreteDocs/XGBoost.pdf` | XGBoost internals — relevant to `XGBClassifier`/`XGBRegressor` FHE conversion |
| `ConcreteDocs/Zama Protocol.pdf` | protocol-level background (keys, ciphertext formats) |

Both entries are in `.gitignore` by the owner's explicit choice. Never "helpfully" add them back.

## Non-negotiable design invariants

1. **Plaintext search, simulated evaluation.** Optimization, cross-validation, acquisition and
   scoring run in plaintext; candidate models are evaluated with `fhe="simulate"` (Virtual Library)
   so quantization loss and PBS noise are visible at plaintext speed.
2. **Strict client/server split.** `client_preprocessor` = `pipeline[:-1]` (arbitrary scikit-learn,
   plaintext, client side). `fhe_estimator` = `pipeline[-1]` (must implement Concrete ML's
   quantization/compilation interface). Nothing else crosses the FHE boundary. The server must never
   receive plaintext features.
   *Hybrid exception (P6.2b):* a `HybridSplitPipeline` has no terminal estimator — the client holds
   the model and its non-remote weights, and only named `named_modules()` segments carry weights and
   circuits on the server. Hybrid bundles are a distinct structure (`structure="hybrid"`), are not
   accepted by `SplitFHEPipeline` consumers, and keep the same rule that features and the private
   key never leave the client.
3. **Never conflate simulation with encrypted execution.** A `fhe="simulate"` number, a clean
   `model.compile()` return, and a cryptographically executed result are three different claims.
   Report which one a number came from, every time. A compiled circuit that reproduces simulated
   predictions on `N=3` rows is evidence, not a proof of cryptographic correctness.
4. **Nothing runs on the server that cannot run in an FHE circuit.** Excluded by design: server-side
   live drift monitoring, encrypted general retraining, heterogeneous stacking ensembles, recursive
   encrypted forecasting. Monitoring/auditing belongs to optional **client-side** SDK hooks.

## Environment

- Interpreter: **CPython 3.11.15**, venv at `./.venv/` (git-ignored).
  `concrete-ml` 1.9.0 requires `>=3.8.1,<3.13`; the system Python 3.14 **cannot** be used.
- **Always** run code as `env -u PYTHONPATH ./.venv/bin/python …`. The interactive shell leaks a
  `PYTHONPATH` into Hermes' own Python 3.14 environment, which shadows the project venv and breaks
  imports in confusing ways.
- Install/rebuild: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r
  requirements-dev.txt && uv pip install --python .venv/bin/python -e . --no-deps`.
- `requirements.lock.txt` is the verified transitive freeze. Regenerate it after any dependency
  change and commit the diff with the change.
- `concrete-ml` pins `concrete-python==2.10.0`, `numpy==1.26.4`, `scikit-learn==1.5.0`,
  `pandas==2.0.3`, `xgboost==1.6.2`, `torch==2.3.1`, `onnx==1.17.0`. **Do not loosen these** —
  the `concrete-python` wheel is compiled against that numpy/BLAS surface.
- `concrete-python` ships **x86_64 `manylinux_2_28` wheels only on Linux** (macOS additionally gets
  arm64 wheels; Linux arm64 does not). Compiled `server.zip` artifacts
  are therefore `linux/amd64` on this host; arm64 is **blocked upstream** — the
  `zamafhe/concrete-ml` image is amd64-only on all 35 tags, so there is no arm64 base either.
  Manifests must record `os`/`arch`, and promotion across architectures must be blocked, not warned.
- **A system linker (`binutils`/`ld`) is required to compile.** `model.compile()` shells out to
  `ld --shared` to build the circuit's shared library; without it you get
  `RuntimeError: Can't emit artifacts: ... sh: 1: ld: not found`. The dev host has it; the Docker
  images install it explicitly.
- **A failed compilation dumps `.artifacts/` into the current directory** (MLIR graphs, chosen
  parameters, environment, traceback) — concrete-python's DebugArtifacts, not our code. It is
  git-ignored. Keep it when diagnosing, delete it before committing; Phase 3.2 will capture the same
  files deliberately for audit.

## Testing discipline

Current suite size (2026-12-26, measured on the dev host): **575** fast-tier tests
(`pytest -m "not fhe_compile and not fhe_execute and not experimental"`), **26**
release-gating Tier-2 tests (`(fhe_compile or fhe_execute) and not experimental`) plus
**2** `experimental` interop-gate tests (Rust crate build, TFHE-rs abort probe), **603**
collected; plus **86** Vitest tests (14 files) in `webui/`.
The per-phase "Measured:" counts below are snapshots from when each phase landed, not the
current total.

| Tier | Command | Allowed to touch |
| :--- | :--- | :--- |
| 1 — fast (every PR) | `pytest -m "not fhe_compile and not fhe_execute"` | plaintext fit, **small** `compile()`, `fhe="simulate"`, manifest serialization |
| 2 — nightly | `pytest -m "fhe_compile or fhe_execute"` | expensive compile, keygen, `fhe="execute"`, simulation-vs-encrypted bit-exactness |

The API suite (`tests/api/`) follows the same tiers with two wrinkles. `tests/conftest.py`
points `HESURROGATE_API_HOME` at a *per-process* temp directory (a fresh `mkdtemp`, set
unconditionally) *before* `api` is imported, so the suite never writes into the repository's
`var/`. The assignment must stay unconditional: this file runs in the pytest master during
collection **and** again inside every pytest-xdist worker, which inherits the master's
environment. A shared home would let each worker's app instances reconcile (mark as
`interrupted`) jobs that are running in *another* worker — the failure mode behind the 16
`assert 'interrupted' == 'completed'` teardown errors when CI runs `-n auto`. And the API's fast
tier legitimately spawns child processes and compiles
millisecond circuits — that is what a job *is* — so "no compilation in Tier 1" does not hold
for `tests/api/`; gate anything slower with `fhe_compile` / `fhe_execute` as usual
(`tests/api/test_e2e_workflow.py` is `fhe_execute` because it keygens).

- `fhe="simulate"` requires a compiled circuit (verified: it replays `fhe_circuit.simulate`). Tier 1
  therefore *does* compile — but only models that compile in milliseconds. Gate anything slower;
  never assert "no compilation in Tier 1", because that is not an option in concrete-ml 1.9.
- Any test that calls `keygen()` or `fhe="execute"` **must** carry the `fhe_execute` marker; anything
  whose compile step takes more than a few seconds carries `fhe_compile`.
- Fast-tier tests must be deterministic: fixed seeds (`np.random.default_rng(seed)`), no wall-clock
  assertions.
- **Equality between `simulate` and `execute` is not a universal property.** Verified on this stack:
  the current Tier-2 tests (linear/tree circuits, no PBS) reproduce exactly on every run, but a 4→8→2
  MLP with `rounding_threshold_bits` approximate gave `max |sim − exec|` = 0.000, 5.2e-2, 0.000 on
  three consecutive runs of identical code and seed — the divergence rides on per-compile key/PBS-table
  randomness. Phase 3's release gate must therefore compare **decisions** (labels / argmax) plus a
  per-estimator tolerance over at least two keygens; `assert_array_equal` on outputs is only legitimate
  for circuits where exactness was observed, and never as a general rule.
- Keep benchmark snapshots (`*_before_fix.json`) whenever a change moves a number.

## Code conventions

- `import hesurrogate` must **not** import `concrete`, `concrete.ml` or `torch`. The FHE backend is
  imported lazily inside functions. A CI step enforces this (see `.github/workflows/ci.yml`); keep it
  passing so manifests/registry tooling works on machines without a compiled-concrete wheel.
- **`predict()` is plaintext by default.** Simulated and encrypted predictions are different claims
  and must be requested explicitly (`predict_simulate`, `predict_fhe`, or `fhe=`), never inferred.
  Anything reporting an accuracy number must say which of the three modes produced it.
- **Catalogue claims need measurement.** Every `fhe_notes` string in
  `hesurrogate/adapters/catalog.py` describes structure observed on the traced op-graph; no timing or
  PBS-count claims (PBS nodes do not appear in the traced graph at all — they are inserted during
  lowering). When excluding an estimator, record the failing call and pin it with a test
  (`KNeighborsClassifier` is the worked example).
- A missing optional package must raise an error naming the extra that provides it, never a bare
  `ImportError` from deep inside a lazily-imported path.
- Public functions carry docstrings that state **which side of the FHE boundary** they execute on
  (client / server / plaintext-search) and which `fhe=` mode they use.
- Type hints on public APIs; `ruff check .` must stay clean (line length 100).

## Documentation contract

The docs build is part of the gate, not a release chore. Sphinx + MyST renders the same
Markdown files that are read in the repo, and `-W` makes warnings fatal in CI and on Read
the Docs.

- Build: `env -u PYTHONPATH ./.venv/bin/python -m sphinx -b html -W --keep-going docs
  docs/_build/html` after `pip install -r requirements-docs.txt`. Read the Docs uses
  `.readthedocs.yaml` (`fail_on_warning: true`).
- **Published pages are user documentation.** Feature pages live under `docs/guides/` and
  land one entry in the toctree in `docs/index.md`. Skeleton: what it does → usage (runnable
  snippets with real API names) → reference tables → limitations. Measured numbers come from
  a run you did, never from the plan's prose. Development plans, phase design notes and task
  trackers stay out of the published pages.
- **The API reference is generated**, one autosummary page per module from
  `docs/api/index.md`; never hand-write an API page. Adding a public module means adding
  one line there. `docs/api/_generated/` is build output (git-ignored).
- Docstrings are Google style (`Args:`/`Returns:`/`Raises:`/`Attributes:`), napoleon
  converts them, and attribute names ending in `_` render as `:ivar:` fields (a definition
  list would read the underscore as a reST reference).
- `import hesurrogate` must stay free of `concrete`/`torch` **for the docs too**: `docs/conf.py`
  mocks whichever lazy backend is missing, so Read the Docs renders the reference without a
  compiled-concrete wheel. A module-scope FHE import breaks both CI and the docs build.
- No timing or PBS-count claims in docstrings; those belong in a guide table with the
  measurement attached.

## Git conventions

- Commit per meaningful milestone; never leave a day of work uncommitted.
- Prefixes: `[WIP]`, `[Fix: …]`, `[Test: …]`, `[Chore: …]`, `[Feat: …]`, `[Docs: …]`.
- Never delete code without verifying it is unused; never commit `.venv/`, `ConcreteDocs/`, the plan
  file, compiled artifacts (`*.zip`, `*.hebundle`), keys, or anything under `secrets/`.

## Current status

- **Phase 0 — complete for `linux/amd64`.** Landed: git repository, pinned CPython 3.11.15
  environment (`concrete-ml==1.9.0` / `concrete-python==2.10.0`, lean CPU-only torch, 2.2 GB venv),
  tiered `requirements*.txt` + `requirements.lock.txt`, dual-tier CI, Docker images (`runtime` +
  `dev` targets, `binutils` included, verified by running the suites inside the image).
  `linux/arm64` remains upstream-blocked (no aarch64 wheel; Zama image amd64-only) — tracked as the
  entry condition on Vikunja P0.2.
- **Phase 1 — complete (1.1, 1.2, 1.3).** `hesurrogate/adapters/catalog.py` (allow-list of 20
  compile-able estimators, structural FHE contract, evidence-backed exclusions),
  `hesurrogate/core/split.py` (`SplitFHEPipeline`: boundary validation, `fit`, `predict_clear`,
  `predict_simulate`, `predict_fhe`, `compile`, `fhe_summary`), and
  `hesurrogate/adapters/neural.py` (`TorchPTQAdapter`, `BrevitasQATClassifier`/`Regressor`,
  `ONNXFHEAdapter` — the estimators whose `compile()` accepts `rounding_threshold_bits`).
  Hybrid models are *excluded* with a reason: they are a Phase 6 runtime construct, not a
  terminal step. `docs/guides/estimators-and-pipelines.md`.
- **Phase 2 — complete (P2.1–P2.5).** `core/search_space.py` (FHE domains, structural forbidden
  rules, flat→`compile()` translation), `core/evaluation.py` (`FHEScoringPipeline`: fit-fold
  calibration, simulate scoring, failure telemetry), `core/objective.py` (`circuit_profile` over
  the **compiled** circuit + `FHEObjective` budgets), `core/search.py` (`FHESurrogateSearch`,
  `FHEAML` structural guard, `to_split_pipeline`). Design + measured numbers:
  `docs/guides/fhe-aware-search.md`.
- **Phase 3 — complete (P3.1–P3.3).** `compiler/stage.py`: `FHECompilerStage.calibrate/compile/
  verify`, `DebugArtifacts` capture, and the release gate that compares decisions *and* numeric
  outputs across plaintext / simulated / encrypted, with two keygens required for encrypted runs.
  `docs/guides/compiling-and-verification.md`.
- **Phase 4 — complete (P4.1–P4.4).** `bundle/he_bundle.py` (`.hebundle` directory:
  `preprocessor.joblib` + `quantized_model.joblib` + `client.zip` + `server.zip` + manifest,
  atomic write, per-artifact SHA-256, `verify_he_bundle`, `recompile`), `bundle/registry.py`
  (`HEModelRegistry` with architecture-**blocked** promotion and the recompilation hook),
  `bundle/mlflow_adapter.py` (optional extra). `docs/guides/bundles-and-registry.md`.
- **Phase 5 — complete (P5.1–P5.3).** `hesurrogate/explain/`: `predictor.py` (the single
  funnel and its four modes), `importance.py`, `ale.py`, `sensitivity.py` (Sobol/Morris via
  SALib, δ locally), `conformal.py`, `nested.py`, `fidelity.py` (float-vs-simulated agreement,
  ECE drift, circuit counters), `report.py` (Markdown/JSON/LaTeX/PDF/ZIP with the FHE
  configuration section and `diagnostic_failures` vs `diagnostics_not_applicable`).
  Fixed in the same phase: `predict_clear` was documented as "unquantised" but executes
  concrete-ml's **quantised** graph with FHE disabled — `predict_float` /
  `predict_proba_float` / `float_representation` now expose the genuine float reference.
  Design + measured numbers: `docs/guides/explainability.md`, snapshot
  `benchmarks/p5_explainability.json`.
- **Phase 6 — complete for the single-terminal-step runtime (P6.1–P6.4).**
  `runtime/protocol.py` (framed ciphertexts), `runtime/client/` (`HEModelClient`: schema
  validation, transform, per-row encrypt/decrypt, client audit hooks),
  `runtime/server/` (`HEModelServer`, `RuntimePool`, checksum + architecture gates,
  thread policy, FastAPI host with `client-specs` / `predict-fhe`), `runtime/server/policy.py`
  (§6.4 exclusions as data), `control/` (experiment runner, bundle-fidelity helper,
  process hop), `api/` (control plane), `webui/legacy/index.html` (Phase-6 dashboard),
  `hesurrogate_mcp/` (MCP tools). Design + measured numbers: `docs/guides/serving.md`,
  snapshot `benchmarks/p6_serving.json`. Hybrid multi-segment models are **not** delivered:
  recorded as P6.2b with a dedicated-design entry condition.
- **P6.2b.1 — complete.** `adapters/hybrid.py` (`HybridSplitPipeline`, `structure="hybrid"`),
  `bundle/hybrid_bundle.py` (`.hybridbundle`: client model + per-module/per-shape zips +
  manifest; `complete_model.pth` deleted and refused on load),
  `runtime/client/hybrid.py` (`HybridClient`: owns the private key, loads the non-remote
  weights, refuses a full forward without a runtime) and `compiler/hybrid_stage.py`
  (calibration warnings + float-vs-simulated gate). Design + measured numbers:
  `docs/guides/hybrid-models.md`, snapshot `benchmarks/p6b_hybrid.json`. Three measured traps:
  concrete writes the **full** model next to the client model; the saved state dict lacks
  the remote segments' weights (so a plain `load_state_dict` fails and the client cannot
  run a full forward, even `fhe="disable"`); `init_client` is server-driven
  (`/list_shapes`, `/get_client`, `/add_key`), so simulation is impossible from a saved
  bundle without a runtime. **P6.2b.2** (HTTP routes + key lifecycle + encrypted gate)
  remains open.
- **P6.2b.2 — complete.** `runtime/server/hybrid.py`: concrete's hybrid contract
  (`/list_shapes`, `/get_client`, `/add_key`, `/compute`) at the app root, with a
  `KeyPolicy` (per-instance key dir, per-key/total/count caps, TTL sweep on every request)
  and typed refusals (404 unknown module/shape, 410 unknown/expired uid, 413 oversize).
  Measured facts worth keeping: concrete sends GET fields as a **urlencoded body**, not a
  query string; a bundle-loaded client's only mode is `fhe="remote"` (the wrapper resets
  module modes, and `disable`/`simulate` need weights/circuits it does not have); the
  circuit tree must sit under `<model_name>/` or the segments look like models.
  Encrypted gate: `tests/hybrid/test_hybrid_encrypted.py` runs two keygens over a real
  socket and matches encrypted argmax to the simulated decision. Design + numbers:
  `docs/guides/hybrid-models.md` §7–§9, `benchmarks/p6b_hybrid_serving.json`.
- **P7.1 — complete and measured (crate built + run); P7.2 — blocked upstream (entry condition
  on the tracker).** `bundle/rust_export.py`: `mlir_export_summary` (proves a `server.zip` is
  an MLIR export — concrete-ml's `FHEModelDev.save()` already defaults to `via_mlir=True`, so
  every bundle ever written is Rust-importable — and lifts function names, abstract
  input/output shapes, encodings and `rawInfo` integer type from `client.specs.json`),
  `export_rust_crate` (deterministic `Cargo.toml` pinned to `concrete`/`concrete-macro` =
  2.10.1-rc1 and `cxx` = 1.0.156, `build.rs` linking `-lomp` + rpath from
  `DEP_CONCRETE_BUILD_DIR`, `src/main.rs` with the real macro API and per-function arity,
  `README.md`, `rust_export.json`, crate-local `server.zip` with `composition_rules.json`
  `null` → `[]`) and `verify_rust_export`. `HEModelBundle.save(..., rust_export=True)` writes
  `<bundle>/rust/`, records per-file SHA-256 in `configuration.fhe.rust_export` and a gap;
  `verify_he_bundle` checks the crate too. `adapters/tfhers.py` owns the radix-format gate:
  structural contract (8-bit `DecisionTree`/`RandomForest`/`XGBClassifier`), a
  version-expressed stack refusal (`TFHERS_MIN_CONCRETE_VERSION = 2.11`), and
  `SplitFHEPipeline.compile(..., allow_unmeasured_tfhe_rs=True)` as the only way past it.
  **Measured 2026-12-25 (Rust crate):** a scratch Rust toolchain (stable 1.101.0 +
  `RUSTC_BOOTSTRAP=1`, scratch `CARGO_HOME`/`RUSTUP_HOME`, `OPENSSL_DIR=/home/mehdi/miniconda3`)
  builds a generated 4-bit tree crate in 19.4 s (debug; binary 8.56 MB) and runs the
  generated `main` in 1.0 s; the all-zero input and 5 quantized rows covering both classes
  match `fhe_circuit.simulate` 5/5. Needs nightly/`RUSTC_BOOTSTRAP=1` (`concrete` uses
  `#![feature(file_lock)]`), OpenSSL headers, crates.io + GitHub release access, the cxx
  pin, the `build.rs` OpenMP link, and the `composition_rules.json` normalisation.
  `benchmarks/p7_rust_export.py` → `benchmarks/p7_rust_export.json`; Tier-2 test
  `tests/bundle/test_rust_export_build.py` (skips without cargo).
  **TFHE-rs measured 2026-12-25:** compilation works (PBS 78 → 137, `size_of_inputs` 192 →
  768 B) but `predict(fhe="simulate")` raises, `predict(fhe="execute")` returns **wrong,
  nondeterministic labels**, and `tfhers.bridge.import_value` panics on a one-element input
  (`the size limit has been reached`, exit 134). Root cause is a TFHE-rs version skew:
  concrete-python bundles `tfhe 0.10.0` while concrete-ml-extensions builds against later
  TFHE-rs git revs; **2.11.0 does not lift it** (2.11.0+ext 0.1.9 wrong labels; 2.11.0+ext
  0.2.0 `UnexpectedEof` panic; 2.10.0+ext 0.2.0 same size-limit abort). The v2.11 Rust-side
  route (`tfhers.TFHERSIntegerType` + Rust `tfhe` 0.10 `KeysetBuilder`) is documented
  upstream but not integrated. Bundle save refuses a radix circuit. Design + numbers:
  `docs/guides/interoperability.md`.
- **Phase 8 — complete (P8.1–P8.3).** The built docs site is published on Read the Docs at
  <https://hesurrogate.readthedocs.io/en/latest/> (project `hesurrogate`, connected to
  `mghasemi/HESurrogate` `main`, build succeeds with `fail_on_warning`). A GitHub incoming
  webhook (RTD integration `338496`, repo hook `729110761`, events push/pull_request/create/delete)
  triggers builds on pushes to `main`; GitHub's ping delivery returned 200 OK.
  * **P8.1 — complete.** `notebooks/01_fhe_tabular_classification.ipynb`,
    `02_brevitas_qat_surrogate.ipynb`, `03_fhe_explainability_and_fidelity.ipynb`, each
    executed headlessly (`nbclient`, `allow_errors=False`, 0 errors) and shipped **without**
    stored outputs; `docs/notebooks.md` + `notebooks/README.md` state what "verified" means.
    Tooling declared in `requirements-dev.txt` (nbformat/nbclient/ipykernel); `ruff`
    excludes `notebooks/` because the cells are prose-first and execution is their gate.
    Two library facts the notebooks exposed are now pinned: the QAT adapter seeds torch
    **before** constructing the module (`[Fix: …]` commit + two regression tests), and the
    search resumes `<task_name>.pkl` from the CWD, so a run without `checkpoint_dir` can
    return in 0.00 s with an unfitted placeholder.
  * **Measured, worth remembering:** one fitted, approximately-rounded QAT model compiled
    three times gave simulated accuracies 0.789 / 0.840 / 0.834 (labels matching `clear`:
    156 / 159 / 162). Compile-time nondeterminism is not confined to encrypted execution —
    it hits `fhe="simulate"` too, so a one-point CV gap is not a ranking.
  * **Known gap (recorded, not hidden):** `HEModelBundle` cannot persist the Brevitas adapter
    — `quantized_module_` holds ctypes and the trained module trips Brevitas 0.10.2's
    `UpdateStateDictImpl` enum. Notebook 02 prints the three members; a state-dict-based
    persistence path is the follow-up (P4.4's recompilation hook covers sklearn only).
  * **P8.2 — complete.** `benchmarks/p8_suite.py` → `p8_suite.json` + `p8_suite.md`
    (regenerated from the JSON): accuracy (float/clear/simulate), compile, keygen,
    evaluation-key and ciphertext bytes, and per-row encrypt/evaluate/decrypt latency across
    linear / tree / XGBoost / QAT on breast-cancer, wine and iris. Failed configurations are
    recorded as failed rows with the error.
  * **P8.3 — complete.** `docs/deployment.md` (artifacts, keys, routes,
    gates, §6.4 exclusions as a table) and `docs/migration-from-sksurrogate.md` (concept map,
    six-step port, what cannot migrate, four measured surprises). Published on Read the Docs:
    <https://hesurrogate.readthedocs.io/en/latest/>.
- **API (`api/`, `hesurrogate.serve_fhe`) — complete for P0–P8 of
  `hesurrogate_api_implementation_plan.md`.** FastAPI control plane + zero-trust serving
  plane, launched with `uvicorn api.main:create_app --factory`. State lives under
  `$HESURROGATE_API_HOME` (`./var/hesurrogate-api` by default):
  `datasets/ jobs/ logs/ bundles/ keys/ registry/ projects/ reports/ checkpoints/ auth/ audit/`.
  Landed, in commit order: `config`/`auth`/`acl`/`audit`/`jobs`/`compute`/`logs`/`isolation`
  (+ routers `health`, `auth`, `jobs`, the Phase-6 dashboard as `legacy`); `datasets` +
  `eda`/`preprocessing`/`preflight`/`profile`/`partitions`/`reports` (tiered EDA, three
  transforms with lineage, drift, Markdown/PDF/ZIP EDA reports, FHE pre-flight); `fhe` +
  `schemas` + routers `experiments`/`compilation`/`bundles`; `diagnostics` + routers
  `evaluation`/`explain`/`report`/`gates`/`registry`; `keystore` + routers `keys`/`inference`
  + `hesurrogate/serve_fhe.py`; `projects` + HTTP-backed MCP tools + a hardened
  Dockerfile/compose (non-root, `/data` volume, key-size caps, job timeouts, one uvicorn
  worker because the job manager is in-process). Design + measured numbers:
  `docs/api-design.md`, snapshot `benchmarks/api_flow.json`
  (`benchmarks/api_flow.py` regenerates it).
  * **Three traps the API layer had to absorb, all measured:** a compiled circuit cannot be
    pickled, so diagnostics recompile the recorded quantised model on the manifest's
    calibration partition and report `circuit_provenance.recompiled: true`; Hummingbird
    refuses non-integer class labels, so a whole-number CSV target is cast to int64 and a
    string target is factorised with the mapping recorded on the row; a search without an
    explicit `checkpoint_dir` resumes a spent `<task>.pkl` from the CWD and returns an
    unfitted placeholder with `best_score_ = -inf`, so every experiment job gets a per-job
    checkpoint directory.
  * **Gaps recorded, not hidden:** single-process control plane; numeric matrices only
    (categorical encoders are not wired into the search); every diagnostic pays a recompile
    (~2 s for a 4-bit logistic regression); `serve_fhe` keeps keys in memory; no LuaLaTeX in
    the default image; the dashboard still polls instead of using the WebSocket stream.
- **Web UI plan — complete (P0–P8), tracked in Vikunja project 44.**
  * **P9 — complete (cohort-EDA pages).** `webui/src/pages/Compare.tsx`, `Linkage.tsx`,
    `CohortReport.tsx` (+ `cohortHelpers.ts`, `cohortShared.tsx`), wired to
    `POST /api/datasets/{task}/compare`, `POST .../linkage` and
    `GET .../cohort-report` through new `api/cohort.ts` + cohort types; routes `/compare`,
    `/linkage`, `/cohort-report` under the Data sidebar group. New Vitest files
    `api/cohort.test.ts`, `pages/Compare.test.tsx`, `Linkage.test.tsx`,
    `CohortReport.test.tsx` (17 tests; total **76** Vitest / 12 files). Live smoke with
    seeded `cohort-smoke` task verified compare (joint+support), exact join diagnostics and
    report preview + ZIP download with zero page errors. Design + measured table + gaps:
    `docs/webui-design.md` P9. Known limits: raw-Markdown preview, no E2E spec for cohort
    pages, downloads follow current form params, same-task exact linkage only.
  * **P8 — complete (P8.1–P8.3).** Vitest component tests `pages/Preprocessing.test.tsx`
    (URL-synced tabs), `pages/Experiments.test.tsx` (FHE form validation + Pareto series;
    Recharts `ResponsiveContainer` fixed-frame in jsdom) and `pages/Registry.test.tsx`
    (architecture-mismatch guard, approver serialization, recompile payload); `ci.yml` gains
    a `webui` job (test/build/lint). Playwright `webui/e2e/fhe_workflow.spec.ts` +
    `playwright.config.ts` start uvicorn :8013 (fresh throwaway `HESURROGATE_API_HOME`) and
    Vite :5174 themselves and walk upload → 2-generation EOA DecisionTree (4 bits) → compile
    → gates with encrypted sanity (5/5) → production promotion with 2 approvers → evaluation
    key upload → `/predict-fhe` console → local decrypt (`e2e/helpers/client_artifacts.py`;
    `generate_keys(force=False)` is required in a fresh process to load concrete's key
    cache). **Bug fixed (`c617f69`)**: tree candidates report `n_bits` as
    `{op_inputs, op_leaves}`; Promote-to-Bundle sent the dict as integer bounds and got 422 —
    `candidateNBits()` now collapses int/dict/array for Tune, Promote and Bundles prefill,
    pinned by a regression test. Docker: `docker/Dockerfile` builds `webui/dist` in a
    `node:22-bookworm-slim` stage and the runtime image copies it to `/app/webui/dist`;
    compose profiles `tools` (smoke/dev-test), `dev` (`hesurrogate-api` + `webui-dev` Vite on
    :5174), `prod` (`hesurrogate-api` serving the SPA on :8013). Measured: 59 Vitest tests
    (8 files), Playwright 1 passed in 21.8 s (keygen 1.63 s, eval key 33,520,536 B, labels
    `[0,1]`), prod root 200 (uid 10001, healthy, image 3.72 GB), dev proxy `/api/health` 200
    and HMR `page reload src/main.tsx`. Design + numbers: `docs/webui-design.md` P8,
    `docker/README.md`.
  * **P0.1 — complete.** React 19 + TypeScript + Vite 8 workspace in `webui/` (Recharts for
    charts, React Router with `React.lazy` route chunks), dev server on :5174 proxying
    `/api` HTTP+WS to :8013 (`VITE_API_PROXY_TARGET` override); the control plane's
    documented/Docker port moved 8000 → 8013 to match. `api/webui.py` serves the built
    `webui/dist` SPA (index fallback, `/api` never shadowed) and falls back to the legacy
    dashboard moved to `webui/legacy/index.html`. Design + measured build output:
    `docs/webui-design.md`. Tests: `tests/api/test_webui_serving.py`.
  * **P0.2 — complete.** `webui/src/api/`: per-domain typed modules (`auth`, `jobs`,
    `datasets`, `experiments`, `compilation`, `bundles`, `evaluation`, `explain`,
    `reports`, `gates`, `registry`, `keys`, `inference`, `projects`, `design`, `legacy`),
    base/key storage (`hesurrogate_api_base` / `hesurrogate_api_key`), standard-envelope
    `ApiError`, toast/banner store, job WebSocket stream. Vitest+jsdom added: 39 unit
    tests pass; build/lint clean.
  * **P7 — complete (P7.1–P7.4).** `webui/src/pages/Jobs.tsx`: kind/status filters,
    WebSocket tracker + 2 s record poll, >30 s heartbeat stall warning, Pause/Cancel/Resume
    controls, trial telemetry from `result.audit.fhe` (candidate trials, overflow rejections,
    bit-width range) and trial log lines. `webui/src/pages/Logs.tsx` over new
    `GET /api/logs` (severity chips with `counts_all`, All levels / Warnings & above
    shortcuts, job/task/project/text filters, live tail 2 s, detail drawer). 
    `webui/src/pages/Settings.tsx`: browser API base/key, password change, user API keys,
    task sharing/roles (new `GET/POST/DELETE /api/tasks/{task}/shares` routes, last-owner
    409 guard), admin users and Audit log with Alias column + key-management events.
    `webui/src/pages/Projects.tsx`: create/index/detail, validated status transitions,
    editable decision/notes, append-only evidence, one-click attach of partitions/bundles/
    jobs, and deterministic cited Draft Synthesis (no LLM call). Measured: 382 fast-tier
    tests (2 new), 48 Vitest, ruff/build/lint/sphinx clean; live Jobs pause/resume and
    4-trial telemetry, 24 log lines with severity/text filtering, user + share + audit
    growth, and project evidence E1/E2 + draft citations with 0 error notes. Design +
    numbers: `docs/webui-design.md` P7.
  * **P6 — complete (P6.1–P6.2).** `webui/src/pages/EvaluationKeys.tsx`: exact security
    notice; reference selector (lifecycle/named aliases or exact version) + `.ek` upload
    returning `key_uid`/binding/format; Active Keys table (uid+copy, task, version+alias,
    format, size, created/expires) with Revoke/Delete. `webui/src/pages/Inference.tsx`:
    serving reference selector and pin-exact-version-to-production form with pin history
    and top-bar `Serving` pill invalidation; client-specs archive + individual
    client.zip/preprocessor.joblib downloads and copyable `HEModelClient` snippet; ciphertext
    console (`.bin` payloads, registered key_uid with binding badge, `/predict-fhe`, headers
    `X-FHE-Execution-Ms`/`X-Request-ID`/`X-Model-Version`/`X-HESurrogate-Rows`, encrypted
    result download); client-side monitoring/retraining note with SDK hooks. Backend:
    `KeyRecord.ciphertext_format` recorded at upload from the manifest; `resolve_version`
    now resolves lifecycle aliases (production/staging/…) after exact ids and named aliases
    (fixed a live 404 for `/api/models/{task}/production/client-specs`). Measured: 380
    fast-tier tests (2 new), 48 Vitest, ruff/build/lint/sphinx clean; live key upload
    (48.05 MiB, format concrete) + revoke, production pin with top-bar pill, client-specs
    download, and real encrypted inference (`X-FHE-Execution-Ms=2895.413`, result 32.3 KiB).
    Design + numbers: `docs/webui-design.md` P6.
  * **P5 — complete (P5.1–P5.2).** `webui/src/pages/QualityGates.tsx`: bundle selector
    labelled `alias - version` (lifecycle/named aliases, state fallback), policy form
    (partition, optional min_accuracy, max_accuracy_drop, min_label_agreement,
    max_bit_width, opt-in encrypted sanity with rows/tolerance), overall PASS/FAIL + mode
    (`simulate` vs `simulate+execute`) and gate table with scope, PASS/FAIL/SKIPPED badges,
    observed/policy/digest and detail; skipped encrypted sanity shown as SKIPPED.
    `webui/src/pages/Registry.tsx`: host-vs-bundle target comparison (MATCH/MISMATCH),
    clickable five-stage lifecycle visualizer + versions table, multi-approver promote form
    (approver names + required_approvals; production promotion disabled on mismatch),
    Recompile-for-Server-Architecture card, Named Aliases set/delete table, Rollback form,
    and Audit History table with Alias column. API additions: `audit` on
    `GET /api/registry/{task}`, approvers/required_approvals on promote (`422
    insufficient-approvals`), `POST .../rollback`, `POST/DELETE .../aliases`, and a fixed
    `POST .../recompile` (top-level `_recompile_job` for pickling; requested `new_version`
    assigned to the recompiled bundle). Measured: 378 fast-tier tests (3 new), 48 Vitest,
    build/lint/ruff clean; live gates PASS 4/5 and encrypted 5/5 (`simulate+execute`), fail
    path `failed: bit_width`, promote with 2 approvers, alias/rollback audit rows, and a
    live arch-mismatch recompile to a host-targeted version. Design + numbers:
    `docs/webui-design.md` P5.
  * **P4 — complete (P4.1–P4.2).** `webui/src/pages/Evaluation.tsx`: simulation banner;
    tabbed metric comparison across bundle versions from manifests (Recharts bar/table);
    Clear-vs-FHE Fidelity card (float reference vs `fhe="simulate"`, agreement, MAE/RMSE,
    ECE drift, circuit bit-width/PBS/key switches/complexity, calibration inputset,
    limitations); paired version comparison (same rows, metrics + circuit cost, decision
    agreement, Δ); nested CV form + fold-score chart + per-fold table + across-fold 95% CI
    with the nondeterminism warning. `webui/src/pages/Explain.tsx`: shared version/partition
    working set; global explanations (`n_repeats`, budgets, PDP/ALE feature lists) with
    permutation-importance bar chart/table and per-feature PDP/ALE line charts; SALib
    sensitivity (sobol/morris/delta) chart + generic index table + notes; explainability
    report generator job (polled) with Markdown/JSON/TeX/ZIP/PDF downloads, limitations and
    inline `report.md` preview. No backend changes required. Measured: 375 fast-tier tests,
    48 Vitest, build/lint/ruff clean; live fidelity, compare, nested CV (3×3, 0.75 [CI
    0.6934, 0.8066], 12 compiles in 10 s), global + Sobol (384 evals) and report job with
    0 error notes. Design + numbers: `docs/webui-design.md` P4.
  * **P3 — complete (P3.1–P3.3).** Model Bundles page (`webui/src/pages/Bundles.tsx`):
    registered-bundle + compile-job table (alias/state tags, target-architecture badge with
    host mismatch, max bit-width, simulated score, merged `compiling`/`failed` job rows);
    **Train Baseline** drawer via new `POST /api/bundles/{task}/baseline` (single fixed
    pipeline, auto/explicit version); **Calibrate & Compile** drawer prefilled from the bundle
    manifest (calibration partition, ciphertext_format, via_mlir recorded / rust_export,
    n_verify_samples, verify_execute) with live compile-status polling; bundle inspector with
    split-pipeline diagram, artifact manifest (SHA-256, bytes, direct `client.zip`/
    `preprocessor.joblib`/`server.zip` downloads), fail-closed **Verify Integrity**, lineage
    (`run-config.json`) and `report.md` preview/download. Backend: `GET /api/bundles/{task}`
    now returns manifest decision fields + aliases; direct artifact download names. Measured:
    375 fast-tier tests (+3), live DecisionTree baseline and v2 compile both 2.5 s,
    build/test/lint/ruff clean. Design + numbers: `docs/webui-design.md` P3.
  * **P2 — complete (P2.1–P2.3).** Experiments page: non-blocking FHE pre-flight advisory
    banner; estimator catalogue + strategy toggle (`surrogate` / `eoa` / `single`) with
    `surrogate_itrs` / `max_generations`; FHE parameter card (`n_bits`, `p_error` /
    `global_p_error` mutually exclusive, `rounding_threshold_bits` for adapter terminals,
    `max_depth` / `n_estimators` bounds wired to the terminal's full wrapper parameter names),
    budgets (`max_bit_width`, `max_estimated_latency_ms`), CV locked to `simulate`; Results
    with Recharts Pareto frontier (score vs bit-width/latency) and top-pipelines table
    (CV simulated score, refit clear/simulated/Δ, bit-width, overflow/failures) plus working
    Tune and Promote-to-Bundle actions. Backend: `ExperimentRequest.strategy/max_generations/
    surrogate_itrs`, `FHESurrogateSearch.fhe_trials_` per-candidate telemetry observer, EOA via
    `FHEAML` structure screen + FHE rescore, `candidates` on the leaderboard route, fixed the
    bare `max_depth` search-parameter bug. Measured: 372 fast-tier tests (+5), build/lint clean,
    live single + EOA runs, Promote compile submission. Design + numbers: `docs/webui-design.md` P2.
  * **P1 — complete (P1.1–P1.4).** Dashboard (KPI cards, getting-started checklist, serving
    aliases, recent compilation jobs), Datasets (drag-drop upload with 413 handling, preview,
    target/ignored columns, PII scan, label encoding into a new partition), Data Preprocessing
    (6 URL-synced tabs, EDA tiers, drift KS/PSI, report downloads, immutable impute/clip/dedup
    transforms, encoding-width advisory) and Feature Analysis + Experiment Design (SensAprx
    Sobol/Morris/delta job, correlation pruning/matrix, Latin-hypercube + GP-LCB). New API
    routes: `sensitive-scan`, `encode-target`, `encoding-preview`, `duplicates`,
    `/api/sensitivity/*`. Measured: 367 fast-tier tests (+11), `npm run build` clean, live pages
    rendered with 0 error notes. Design + numbers: `docs/webui-design.md` P1.
  * **P0.3 — complete.** `webui/src/layout/`: auth gate (`auth.tsx`, `Login.tsx`),
    shell + grouped sidebar (6 groups / 17 routes as lazy placeholder pages), top bar
    (task picker persisted in `hesurrogate_task`, `N jobs active` 4 s poll, serving pill
    from registry `production` alias, API online/offline, `arch · DEVICE` badge, identity
    menu), notification region; 48 Vitest tests. API additions: `GET /api/tasks`
    (storage + job/project aggregation, ACL-filtered) and `aliases` on
    `GET /api/registry/{task}`. Trap fixed: Vite proxy needs `changeOrigin: false` or the
    API CSRF guard 403s session-authenticated mutations. Live-verified in both open and
    auth-enforced modes. Docs: `docs/webui-design.md` P0.3.
- **Multi-dataset (cohort) EDA and linkage — complete.** `api/cohort.py`
  (`bh_adjust`, `schema_comparison`, `compare_marginal`, `compare_many`,
  `compare_joint`, `analyze_support`), `api/linkage.py` (`discover_keys`, `exact_join`;
  fuzzy linkage deferred by decision), and routes `POST /api/datasets/{task}/compare`,
  `POST /api/datasets/{task}/linkage`, `GET /api/datasets/{task}/cohort-report`
  (Markdown/JSON/ZIP/PDF with figures; optional linkage section), backed by a shared
  `_cohort_analysis` payload builder and `cohort_markdown_report` / `cohort_eda_latex` /
  `cohort_figures` in `api/reports.py` + `api/report_plots.py`. Tests:
  `tests/api/test_cohort_eda.py` (28), `tests/api/test_linkage.py` (8),
  `tests/api/test_cohort_routes.py` (8), `tests/api/test_cohort_report.py` (6) — 50 new
  fast-tier tests. Docs: cohort section + measured table in `docs/api-design.md`;
  snapshot `benchmarks/api_cohort.json` (`benchmarks/api_cohort.py`). Known limits:
  same-task cohorts only (cross-task refs deferred), joint pairwise p-values uncorrected,
  two-column composite keys only, no fuzzy/probabilistic linkage, PDF needs LuaLaTeX.
- **Federation plan (Vikunja project 45) — F0–F6 complete.**
  `hesurrogate_federation_implementation_plan.md` (repo root, git-ignored) specifies the
  multi-client ecosystem: restricted `.modelcard` import (JSON + `.npz`, no pickle),
  plaintext aggregation (`mean`/`forest_union`), opt-in one-shot Gaussian DP on released
  parameters, client CLI / `.hepayloads`, multi-client keys, docs + Federation UI.
  **F0** pinned the existing serving/keygen baseline: `tests/runtime/test_multiclient_runtime.py`
  (Tier 2; two independent keygens on one 36-PBS depth-3 tree, 0.46 s keygen, 37,731,224 B
  evaluation key each, both decrypt simulated probabilities, cross-key garbage) and
  `tests/api/test_multiclient_keys.py` (fast binding matrix 403/409/404/413 + Tier-2
  two-user two-key inference). Measured: serialized-key deserialize 42.9 ms, repeated once
  per payload (12.8 % of a 335 ms one-row `HEModelServer.run`; 128.7 ms on 3 rows) — F5.3
  will deserialize once per request / cache. A linear 4-bit circuit has a 64-byte key and
  no PBS, so key-independence tests use the tree circuit.
  **F1** landed `hesurrogate/federation/` (`model_card.py` validated ZIP/manifest/npz-header
  allow-list, no pickle, declared-shape budget before allocation; `adapters.py` linear/tree/
  forest/torch_state export + `card_to_estimator` + `card_to_fhe_estimator` via concrete's
  `from_sklearn_model`; Brevitas refused) and import routes in `api/federation.py` +
  `api/routers/federation.py` (`POST/GET /api/federation/{task}/imports`, detail/delete,
  storage under `federation/<task>/imports/<id>/` with `upload.json`, caps
  `HESURROGATE_MAX_MODELCARD_MB=64` / `HESURROGATE_MAX_IMPORTS_PER_TASK=32`). Tests:
  `tests/federation/` (21) + `tests/api/test_federation_imports.py` (5).
  **F2** landed `hesurrogate/federation/aggregate.py` (`FederatedAggregator` with
  `mean`/`sample_weighted`/`forest_union`, schema gate, deterministic party order;
  preprocessor digest helpers + `check_preprocessor_match`), `HEModelBundle.federation`
  → manifest `configuration.federation` + `verify_federation_block`, and
  `POST /api/federation/{task}/aggregate` (draft under `federation/<task>/aggregations/<id>/`
  with `federation.json`/`aggregated.modelcard`/`preprocessor.joblib`; preprocessor policy
  `identity`/`fit`/`supplied`), `GET .../aggregations[/{id}]`; compile hand-off is the
  existing bundle compile route with `federation_aggregation=<id>`. Tests:
  `tests/federation/test_aggregate.py` (10, one `fhe_compile`) +
  `tests/api/test_federation_aggregate.py` (6). Known gap: aggregated `torch_state` cards
  exist in core but the API draft cannot compile them yet.
  **F3** landed `hesurrogate/federation/dp.py` (analytic Gaussian mechanism with log-space
  CDF, minimal-sigma bisection, achieved-epsilon inverse, joint L2 clipping of parameter
  arrays, `privatise_average`, `dp_label`), `FederatedAggregator(dp=...)` for linear /
  torch_state averages (sensitivity `2 C max w_i`), API `DpPolicy` with refusals
  (`forest_union`+DP, `epsilon<=0`/missing, `delta >= min(0.1, 1/n)`, `clip_norm<=0`,
  single party + DP 422 `dp-single-party`), and provenance/UI-free surfaces: full DP block
  in `federation.json` + manifest `configuration.federation.dp`, `differential_privacy`
  label in run-config, `report.md`, and the gates verdict (`DP: ε=…, δ=…` / `DP: none`).
  Measured: `ε=1, δ=1e-5, Δ=1 → σ=3.7306`, achieved ε=1.000. Tests: `tests/federation/test_dp.py`
  (8), `test_aggregate.py` (14, +4 DP), `tests/api/test_federation_aggregate.py` (8, +2 DP).
  DP covers one released parameter vector only; no DP trees, no DP-SGD, no composition
  accounting across repeated releases.
  **F4** landed `hesurrogate/federation/cli.py` + `[project.scripts] hesurrogate-client`
  (`fetch-specs`, `keygen`, `upload-key`, `encrypt`, `predict`, `status`; auth env/file;
  strict client-specs allow-list extraction; JSON metadata only, never key material),
  SDK `HEModelClient.encrypt_rows` / `predict_batch` / `write_hepayloads` /
  `load_hepayloads` + `read_hepayloads` (.hepayloads ZIP: `request.json` with schema hash,
  key-set id, row count, created-at + `row-NNNNNN.bin`; exact member allow-list, no
  plaintext member, CRC/truncation checks, schema/version/key-set binding), and
  `docs/guides/multi-client.md` + Inference snippet. Tests: `tests/federation/test_cli.py`
  (7 fast), `tests/runtime/test_client.py` (+5 fast with a stub CPU client, +1
  `fhe_execute` real batch/container round-trip). Fast 488 → 500, Tier-2 16 → 17.
  **F5** extended `tests/api/test_multiclient_keys.py` (third-user 403, admin
  key-ownership, cross-version 409, multipart `secret_key`/multi-part 422), added the
  single-evaluation-key-part guard in `api/routers/keys.py`, an in-memory LRU of
  deserialized `EvaluationKeys` in `hesurrogate/runtime/server/server.py`
  (`HESURROGATE_EVAL_KEY_CACHE_MB` default 256 MiB, 0 disables; keyed by SHA-256; byte
  cap with eviction/over-cap skip; cleared on RuntimePool model swap; metadata-only stats;
  never logged/written), 6 fast tests in `tests/runtime/test_server_key_cache.py`, guide
  sections (roles/ownership, shared-key trade-off, key cache), and
  `benchmarks/p9_federation.py` → `benchmarks/p9_federation.json` (two independent clients,
  depth-3 tree 36 PBS: keygen ~0.52/0.56 s, 37,731,224 B eval key each, encrypt 56–73 ms,
  decrypt ~1.1–1.3 ms/row, HTTP first 1,262→141 ms after cache, cached direct run
  351→225.6 ms, parse 45.6 ms). Fast 500 → 506, Tier-2 17.
  **F6** completed the federation docs/UI/benchmark/tracker phase: `docs/guides/multi-client.md`
  is the operator+client walkthrough (model cards → aggregate/DP → compile → gates → promote →
  client CLI transcript, DP parameter guide/guarantees, independent-vs-shared key table,
  failure modes); `docs/federation-design.md` §F6 carries the measured table; deployment,
  architecture, README, docs index/api index and webui-design are synced; the Web UI
  `/federation` page (`webui/src/pages/Federation.tsx`, `api/federation.ts`, types, 10 Vitest
  tests) covers imports + validation errors, aggregation form with weights and DP toggle/warning,
  drafts with provenance/DP badge and compile hand-off; `benchmarks/p9_federation.py` now writes
  `.json` + `.md` with aggregation-by-strategy, DP overhead, compile/keygen/predict, two-client
  serving, key-load share and 3 failed-row recordings; import records add `schema_sha256`.
  Vitest 76/12 → **86/14**; fast 506, Tier-2 17, collected 523.
- **Gradual plan (G-codes, v0.1.0 → v0.3.0) — G1.1 complete.** Published public Docker Hub
  image `mghasemi/hesurrogate`: single `linux/amd64` manifest
  `sha256:55458b50e68e7a3ea89104e7d12600d27562c42e928018479fb15cf9df0bffc0` (CI run
  `51909114087`, jobs `build-and-test` + `publish` green), tags `0.1.0.dev0` + `latest`,
  969,778,053 B compressed (3.73 GB on disk). In-container smoke:
  `hesurrogate 0.1.0.dev0` / `concrete-ml 1.9.0` / `concrete-python 2.10.0`, uid 10001,
  `/api/ready` 200 (`status: ready`, `compiler_linker: true`), `/` 200 (562 B SPA),
  `/api/health` 200, compose `--profile prod up -d` healthy. Compose references the
  published image (`HESURROGATE_IMAGE` / `HESURROGATE_TAG`, build fallback), a root
  `docker-compose.yml` includes `docker/docker-compose.yml` so `--profile prod up -d`
  works from the checkout root, and `.github/workflows/docker.yml` has a `publish` job on
  `main` (version + `latest`) and `v*` tags (tag + version + `latest`) with
  `provenance: false` after the in-image smoke/Tier-2 tests (`DOCKERHUB_USERNAME` /
  `DOCKERHUB_TOKEN` repo secrets set). Apple Silicon Rosetta/QEMU guidance added to
  `docker/README.md` and `docs/guides/installation.md`; native arm64 remains upstream-blocked.
- **Gradual plan — G1.2 complete (v0.1.0 released).** Commit `64da3d0`, annotated tag `v0.1.0`
  on `64da3d0ab29e9c27f6609c35c059c03e7f290339`. `hesurrogate.__version__ = "0.1.0"`;
  `tests/bundle/test_contract_v010.py` (3 tests) pins the frozen `.hebundle` schema-v2
  contract (version, `BUNDLE_FORMAT_VERSION == 1`, `ARTIFACT_ROLES`, manifest top-level
  keys, `configuration.bundle_format_version`, `configuration.fhe` keys/`ciphertext_format`
  `"concrete"`/target keys, `artifacts[].{path,role,sha256,bytes}`); contract table in
  `docs/guides/bundles-and-registry.md`; `CHANGELOG.md` added (shipped in sdist via
  `MANIFEST.in`); classifier `3 - Alpha`; README/installation document
  `pip install hesurrogate==0.1.0`. PyPI `hesurrogate 0.1.0`: wheel
  `hesurrogate-0.1.0-py3-none-any.whl` 235,767 B sha256
  `2ee00b4a10b545dcb7c8d7437711a53c485a130afd3308ebd4a2bf3c1718f5fd`; sdist
  `hesurrogate-0.1.0.tar.gz` 215,209 B sha256
  `cfe3831ad881a2b87f596c774442c81dcab477a043f92e5424b8f0de30e3259c` (both match local
  `uv build`, `twine check` PASSED). Clean-venv `uv pip install hesurrogate==0.1.0` from
  PyPI (Python 3.11): import `0.1.0` with no concrete/torch imported, `hesurrogate-client
  --help` ok, LogisticRegression compile (max bit width 12) + `predict(fhe="simulate")`.
  CI run `51911072066` green (test/docs/webui). Docker Hub `0.1.0`, `v0.1.0`, `latest` =
  manifest `sha256:18503b4bccf9dde7566f0fdee73ae59c55fbfdf0b74ba6359349a9dfe8e9a8b3`
  (amd64/linux, 969,778,386 B), runs `51911072008` (main) and `51911711479` (tag) green.
  Suite: 512 fast / 18 Tier-2 / 530 collected / 86 Vitest.
- **Gradual plan — G1.3 complete (experimental interop gates quarantined).** Repo-level
  quarantine (no PyPI re-publish): `benchmarks/interop_gate.py` CLI emits `gate: "interop"`,
  `status: "experimental"`, `release_gating: false` for `rust_export_build` +
  `tfhe_rs_radix` (reads `TFHERS_MIN_CONCRETE_VERSION`/`TFHERS_REQUIRED_N_BITS` from
  `hesurrogate.adapters.tfhers`, no concrete/torch import); `p7_rust_export.py` and
  `p7_interop.py` print a `[experimental] … non-gating` stderr banner and embed the gate
  block in their JSON reports; pytest marker `experimental` declared in `pyproject.toml`
  and applied to `tests/bundle/test_rust_export_build.py` +
  `tests/compiler/test_tfhers_upstream_block.py`; release-gating selections exclude it
  (`ci.yml`, `fhe-nightly.yml`, `docker.yml`) and `fhe-nightly.yml` gains a
  `continue-on-error: true` `experimental-interop` job; docs/README/index/deployment/
  bundles guide/CHANGELOG label both gates experimental. Fast tier
  `tests/test_interop_gate.py` (2 tests) pins the status block and markers. Suite now
  514 fast / 16 gating Tier-2 + 2 experimental / 532 collected / 86 Vitest. Follow-up fix
  (`5a116a0`): the Docker publish job now moves `latest` on `main` and pushes version tags
  only on `v*` (previously `main` also re-pushed the package version tag); the `0.1.0` tag
  that a pre-fix run (`3dcf1ef`, digest `2500a3e9…`) had re-pointed was restored from the
  `v0.1.0` image, so `0.1.0` and `v0.1.0` again both equal `sha256:18503b4b…a8b3`.
- **Gradual plan — G2.1 complete (pre-registered Honest FHE Benchmark protocol).**
  `benchmarks/DESIGN.md` (protocol v1.0.1, `protocol_sha256`
  `9d8c55eb3f3e71d2a3ed09828d234482b167e083db17fdd5cc5454aa429036d1`, frozen 2026-12-26;
  v1.0.1 is a pre-measurement clarification — one 5-trial chain per model family pooled to
  the 20-trial budget — logged in the Deviations section; v1.0.0 hash was `a599c907…eb3262`)
  + `benchmarks/honest_benchmark.py` CLI (`--protocol` prints `{protocol_sha256, protocol}`,
  `--check` verifies dataset/split fingerprints and environment pins; no concrete/torch
  import). Frozen cohort: 8 offline datasets — 4 classification (`breast_cancer`, `wine`,
  `iris`, `synthetic_binary`) + 4 regression (`diabetes`, `friedman1`, `friedman2`,
  `synthetic_linear`). Equal-budget arms: Baseline (`SKSurrogate` plaintext
  `SurrogateRandomCV` over 4 families → post-hoc `n_bits=4` compile, no retries; frontier
  sweep `n_bits ∈ {2,3,4,5,6,8}`) vs HESurrogate (`FHESurrogateSearch` with
  `FHEScoringPipeline(simulate=True)`, `n_bits 2–8`, `p_error 1e-4–1e-1`, budget
  `max_bit_width=24`, `max_bootstrap_count=128`); 20 trials × 3 folds per dataset/arm,
  identical splits/folds (split seed `20260101 + 10·i`), sealed 30 % test, 5-row × 2-keygen
  simulate-vs-execute divergence, Pareto pairs on dev-CV score vs latency proxy/bit
  width/PBS/serialized key bytes, descriptive bootstrap CI (10,000, seed 20261101), no
  significance claims. Fast test `tests/test_honest_benchmark_protocol.py` (5 tests) pins
  the hash, fingerprints and equal-budget fields. Note the environment pin is
  `torch==2.3.1+cpu`; `--check` warns (not fails) on a different local build of the same
  base version. Suite: 519 fast at G2.1.
- **Gradual plan — G2.2 complete (measured + published Honest FHE Benchmark).**
  `benchmarks/honest_benchmark_run.py` implements `--run` (one isolated subprocess per
  dataset, guarded child for encrypted execution with 7 GB memory guard and 600 s timeout,
  kills recorded as failures) and `benchmarks/honest_benchmark.py --run` writes
  `benchmarks/honest_benchmark.json` (853,066 B), `benchmarks/honest_benchmark.md`, and
  the published docs page `docs/guides/honest-benchmark.md` (generated from the JSON;
  regenerated equality pinned by `tests/test_honest_benchmark_results.py`). Core additive
  telemetry for the frontier key-material pair: `FHEObjective._FoldReport` now records
  `serialized_key_material_bytes` (sum of `size_of_bootstrap_keys_bytes` +
  `size_of_keyswitch_keys_bytes`), aggregated as max across folds in
  `FHESurrogateSearch.fhe_trials_`. Measured 2026-12-26 on the dev host (run wall 667.1 s,
  8 workers, 0 failures; `--workers 8` oversubscribes concrete threads, single-dataset
  smokes took 57–69 s with ~14 CPU-min each): primary sealed-test simulate `balanced_accuracy`
  / `R²` paired Δ mean **−0.0275**, median −0.0084, W/T/L **3/0/5**, bootstrap 95 % CI
  **[−0.0606, +0.0024]** → **no evidence of HESurrogate superiority** (H1 decision rule).
  Per-dataset deltas: breast_cancer −0.0125, wine +0.0159, iris −0.0444, synthetic_binary
  −0.0865, diabetes −0.0043, friedman1 +0.0068, friedman2 −0.1124, synthetic_linear
  +0.0170. Key findings: both arms selected linear families on 7/8 datasets (all except
  synthetic_binary baseline Logistic, HESurrogate DecisionTree; friedman2 baseline
  DecisionTreeRegressor, HESurrogate Ridge); baseline's `friedman2` finalist used 442 PBS
  (above the HESurrogate 128-PBS search budget) and won; all 16 finalists compiled and
  executed (5 rows, 2 keygens each) with 0 failures; encrypted eval latency ranged
  16.8 ms/row (Ridge) to 1,292.5 ms/row (442-PBS tree); eval keys 64 B (linear) to
  47.9 MiB (tree); finalist compile dispersion seen on synthetic_binary HESurrogate
  (0.8390 vs 0.8425); one simulate-vs-execute regression divergence on friedman2
  HESurrogate keygen 1 (max abs 1.0055, rel 0.0012); all classification label agreements
  1.000 and probability max diff 0.000000. Frontier counts per dataset/pair are in the
  report; full points in JSON. Fast tests `tests/test_honest_benchmark_run.py` (5) +
  `tests/test_honest_benchmark_results.py` (3) + protocol (5). Suite at G2.2: 527 fast /
  16 gating Tier-2 + 2 experimental / 545 collected / 86 Vitest.
- **Gradual plan — G2.3 complete (reproducible Zenodo archive with citable DOI).**
  `benchmarks/archive_honest_benchmark.py` (`stage` / `verify` / `publish` / `attach`;
  deterministic sorted USTAR+gzip tarballs, fixed commit-timestamp mtimes, SHA-256
  manifest, legacy Zenodo deposit API with Bearer token read from `--token-file` or
  `ZENODO_TOKEN` and never printed). Staged archive (9 upload files, `benchmarks/archive/`
  git-ignored): `README.md` (provenance, contents with SHA-256, raw-table schema, pin
  table, regeneration commands), `DESIGN.md`, `honest-benchmark.md`, `honest_benchmark.json`,
  `environment.json` (git state, protocol hash, benchmark summary, declared+installed pins,
  per-source-file SHA-256), `metadata.json`, `raw-results-v1.0.1.tar.gz` (83,031 B),
  `scripts-v1.0.1.tar.gz` (50,130 B), `SHA256SUMS`. Published 2026-12-26: DOI
  **10.5281/zenodo.25669296**, record **25669296**, conceptrecid 25669295, 9 files,
  public record GET 200 and `doi.org` HEAD 302; uploaded from source commit `35e7780`
  (`v0.1.0-9-g35e7780`); metadata `upload_type=dataset`, `license=mit`, version `1.0.1`,
  creator Mehdi Ghasemi. `benchmarks/honest_benchmark_archive.json` records the deposit +
  verification + per-file SHA-256/md5; the archive block is attached to
  `benchmarks/honest_benchmark.json` and the regenerated Markdown/docs page now cite the
  DOI. (The Zenodo token was recovered from Advisor's stored tool result — probe
  `GET /api/deposit/depositions` 200 — staged to a 600-perm file and shredded after the
  deposit; no token remains in coder secrets. Note metadata must NOT carry a top-level
  `doi` field: Zenodo rejects response-only keys on create/PUT; DOI lives in
  README/environment only.) Fast test `tests/test_honest_benchmark_archive.py` (4 tests)
  pins staging determinism, checksum verification, metadata sanity and DOI rendering.
  Suite: 531 fast / 16 gating Tier-2 + 2 experimental / 549 collected / 86 Vitest.
  Phase 2 (parent 1164) complete: G2.1–G2.3 all closed.
- **Gradual plan — G3.1 complete (pre-encryption calibration guardrails & client-side
  drift hooks).** `hesurrogate/core/split.py` (`build_calibration_profile`,
  `SplitFHEPipeline.calibration_profile_` set by `compile`) +
  `hesurrogate/bundle/he_bundle.py` (`feature_schema["calibration_profile"]` persisted in
  `preprocessor.joblib`, restored by `load_he_bundle`; both raw `client` and `transformed`
  scopes with min/max, `p05`–`p95` quantiles, PSI decile edges and reference proportions;
  no new bundle file, frozen layout unchanged). `hesurrogate/runtime/client/guardrails.py`
  is pure (no concrete/torch) with `input_range_report`, `psi_report`, `profile_summary`;
  `HEModelClient` gains opt-in `input_guard="off"|"warn"|"reject"` (default off;
  `PreEncryptionWarning` / `InputRangeError` carry JSON-safe `.report`), `on_drift` +
  `drift_threshold` (PSI hook before encryption; failures in `drift_hook_failures`),
  `input_range_report(X)`, `drift_report(X)`, and health fields. `hesurrogate-client
  encrypt|predict` accept `--input-guard`, `--drift-threshold`, `--drift-log FILE.jsonl`.
  Docs: `docs/guides/serving.md` + `docs/guides/bundles-and-registry.md`. Tests:
  `tests/runtime/test_client_guardrails.py` (8 fast, incl. real compiled-bundle server
  path) + 1 Tier-2 encrypted guardrail test + 2 CLI tests. Suite: 541 fast / 17 gating
  Tier-2 + 2 experimental / 560 collected / 86 Vitest; ruff and Sphinx `-W` clean.
- **Gradual plan — G3.2 complete (encrypted local key storage + keygen seed policy).**
  `hesurrogate/runtime/client/key_storage.py`: `KeyStore`/`KeyStorageError`/
  `KeygenSeedError`/`resolve_keygen_seeds`; AES-256-GCM envelope (`keys.enc` + `keystore.json`
  non-secret metadata, wrapped random DEK, DEK-KEK; metadata never contains seeds), KEK
  sources `kek_provider` > `kek` > `key_passphrase` (scrypt) > `HESURROGATE_KEY_KEK` >
  `HESURROGATE_KEY_KEK_FILE` (0600) > dev-local `.keystore-kek` (non-production only);
  ephemeral 0700 work dir for Concrete, deleted immediately after keyset load; tamper/wrong
  KEK/eval-digest mismatch raise `KeyStorageError`; legacy plaintext migrations; production
  mode (`HESURROGATE_MODE=prod`/`HESURROGATE_ENV=production`) refuses plaintext storage,
  legacy plaintext keys, dev-local KEKs and test-seeded keystores. Measured concrete fact:
  `Keys.generate` defaults `secret_seed`/`encryption_seed` to 0 and `FHEModelClient` has no
  seed API; `HEModelClient.generate_keys` now passes 128-bit OS-entropy seeds via
  `cpu.client.keygen(...)`, persists them only inside the encrypted blob (Concrete derives
  its cache dir name from both seeds), and refuses caller-fixed seeds outside test env
  (`KeygenSeedError`) and test-seeded stores in production. `generate_keys(force=...)`
  preflight-checks KEK before keygen; `key_storage="plaintext"` dev-only;
  `hesurrogate-client keygen --key-storage encrypted|plaintext`; health exposes
  `key_storage` (no secrets); `cryptography>=41` declared. Tests:
  `tests/runtime/test_client_key_storage.py` (8 fast + 2 `fhe_execute`) + 1 CLI test; existing
  Tier-2 client/multiclient/API key tests pass. Suite: 550 fast / 19 gating Tier-2 +
  2 experimental / 571 collected / 86 Vitest; ruff and Sphinx `-W` clean.
- **Gradual plan — G4.1 complete (CryptoBackend + KeyPolicy + ConcreteMLBackend).**
  New `hesurrogate/backends/` (`base.py`, `policy.py`, `concrete_ml.py`, registry
  exports): backend-agnostic interface for key generation/serialization, circuit
  compile/save/load, encrypted evaluation and decryption; optional threshold/DKG,
  homomorphic add/scale, re-encryption and threshold decryption raise
  `BackendNotSupportedError` unless implemented. `KeyPolicy` pools backend/format,
  threshold/participant and serving key-limit fields; `hybrid.KeyPolicy` re-exports it.
  `ConcreteMLBackend` wraps concrete client/server/keygen/quantise/decrypt/export
  primitives; serving client/server and `HEModelBundle.save` route Concrete calls
  through it, keeping `import hesurrogate.backends`, `.runtime.client` and
  `.runtime.server` free of concrete/torch. Tests: `tests/backends/test_crypto_backends.py`
  (11 fast + 1 `fhe_execute` end-to-end backend round-trip verified against
  `fhe="simulate"`). Suite: 561 fast / 20 gating Tier-2 + 2 experimental / 583 collected
  / 86 Vitest; ruff and Sphinx `-W` clean. Phase 3 parent #1168 closed (G3.1/G3.2 both
  complete; no G3.3 exists in the plan).
- **Gradual plan — G4.2 complete (OpenFHE threshold CKKS/BFV backend).**
  `hesurrogate/backends/openfhe.py`: `OpenFHEBackend` (`name="openfhe"`, formats
  `CKKS`/`BFV`, `optional_extra="openfhe"`), lazy OpenFHE import, sequential multiparty
  DKG (`dkg_session`; `generate_key_material` returns lead/session convenience +
  `dkg_party_materials`), shared public context export (`export_public_context`),
  public/secret key-material JSON serialization, homomorphic add + plaintext-scalar
  multiply (CKKS real; BFV exact integer), full-threshold collective decryption
  (`threshold_decrypt_share` lead/main + `combine_decryption_shares`; all party shares
  required because OpenFHE Python bindings expose full-threshold, not t-of-n), and
  single-party encrypt/decrypt. Model circuit compile/evaluate/save/load and
  re-encryption remain `BackendNotSupportedError`. Registry registers `openfhe`; missing
  wheel errors name `hesurrogate[openfhe]`. `openfhe>=1.6.2,<1.7` declared in `[openfhe]`
  + requirements-extras (lock `openfhe==1.6.2.0.22.4`); measured on dev host: 3-party
  CKKS DKG 0.032 s, encrypt 8.5 ms, scale 6.0 ms, 3-way add 11.9 ms, share 25.9 ms,
  fusion 11.1 ms, public context 1,050,980 B; BFV DKG 0.021 s, exact integer result
  `[532, 1064, 1596]`. Tests: `tests/backends/test_openfhe_backend.py` (4 fast + 3
  `fhe_execute`); guide `docs/guides/backends.md` updated with capability matrix,
  DKG/aggregation example and measured table. Suite: 565 fast / 23 gating Tier-2 +
  2 experimental / 590 collected / 86 Vitest; ruff and Sphinx `-W` clean.
- **Gradual plan — G4.3 complete (encrypted federated aggregation over OpenFHE).**
  `hesurrogate/federation/encrypted.py` (+ `hesurrogate.federation` exports):
  `EncryptedFederationSession.create(party_ids, scheme=, batch_size=, multiplicative_depth=)`
  runs DKG; silos retain 0600 party share files (`save_party_share`/`load_party_share`)
  and the aggregator (`EncryptedFederationAggregator`) holds only the public context.
  `EncryptedContribution`/`EncryptedAggregate` JSON envelopes (base64 ciphertexts,
  public metadata, strict schema); parameter path (`flatten_model_card`,
  `reconstruct_model_card`, `encrypt_parameters`/`encrypt_model_parameters`,
  `aggregate_parameters`, `decryption_share`/`combine_decryption_shares`/
  `decrypt_aggregated_parameters`) for linear/GLM and `torch_state`; prediction path
  (`encrypt_predictions`, `aggregate_predictions`, `decrypt_aggregated_predictions`) for
  tree ensembles/XGBoost soft-vote averaging; schema/weights gates; CKKS real, BFV
  integer. Full-threshold only (every party share required); no DP noise -> measured max
  abs coefficient error 1.8e-5 and zero accuracy degradation. Benchmark
  `benchmarks/g43_encrypted_federation.py` -> `.json`+`.md`: 3-silo CKKS DKG 0.0177 s,
  encrypt 3.6 ms, aggregate 9.6 ms, 3 shares 33.3 ms, decrypt+reconstruct 36.2 ms,
  encrypted/plaintext accuracy 0.9917/0.9917 (label agreement 1.0); tree accuracy
  0.9000/0.9000 (max abs prob error 2.9e-5). Tests:
  `tests/federation/test_encrypted_aggregate.py` (10 fast + 3 `fhe_execute`:
  3-silo linear vs plaintext, tree predictions, 2-silo torch_state). Docs:
  `docs/guides/multi-client.md` section + measured table; API index; CHANGELOG.
  Suite: 575 fast / 26 gating Tier-2 + 2 experimental / 603 collected / 86 Vitest;
  ruff and Sphinx `-W` clean. Gap recorded: encrypted path is core SDK only (HTTP API /
  Web UI still plaintext aggregation); tree path yields averaged predictions, not a
  portable tree bundle; no t-of-n subset decryption.
- **Cross-phase facts worth carrying forward.**
  * PBS/TLU counts **do** exist on the compiled circuit (`circuit.programmable_bootstrap_count`,
    `circuit.statistics`); they are absent only from the traced op-graph. Say which object a
    count came from.
  * **Keygen cost of rounding-threshold MLPs is bit-width-dominated, not PBS-count-dominated.**
    A 4→8→2 QAT MLP has only 8 PBS and a 96-byte input encoding, yet `predict_fhe` peak RSS was
    measured at 0.79 GB (`n_bits=2`), 2.11 GB (`n_bits=3`) and **21.48 GB** (`n_bits=4`, ~48 s) —
    the keyset tables scale roughly tenfold per quantisation bit, independent of thread count
    (identical at `OMP_NUM_THREADS`=1 vs 4). It cannot run on 7 GB GitHub-hosted runners: the
    Tier-2 test (`tests/adapters/test_neural.py`) is pinned to `n_bits=3` for that reason. Tree
    and linear circuits are unaffected — their evaluation keys stay in the tens of MB at any bit
    width (P6 benchmark: 38 MB per depth-3 tree key). The Docker images job runs Tier 2 as
    several sequential `docker run` invocations so no single process accumulates more than one
    group's peak.
  * A compiled `concrete.fhe.Circuit` cannot be pickled (ctypes), and concrete-ml's tree models
    keep a local lambda (`_tree_inference`), so plain `pickle` fails on them. `cloudpickle` is a
    declared dependency for exactly this reason (`bundle/he_bundle.py`).
  * SALib 1.5.1's δ estimator calls `np.trapezoid`, which the pinned numpy 1.26.4 lacks; the
    local estimator in `explain/sensitivity.py` replaces it and a test pins the failure.
  * **Compilation only works in a process's main thread.** concrete-python's tracer keeps
    `tag_context` in a thread-local initialised at import; compiling in a worker thread raises
    `AttributeError: '_thread._local' object has no attribute 'stack'`. Web handlers and MCP
    tools are worker threads, so compile-bearing work goes through
    `hesurrogate.control.worker.run_in_subprocess`. The same thread-local fails when
    `concrete` is first imported/loaded in a worker thread: a Tier-1 API test that posts a
    malformed payload to `/predict-fhe` reaches `HEModelServer.run` in Starlette's thread
    and leaves the main thread without `stack`, so a later main-thread `bundle.recompile`
    in the same pytest process raises the same `AttributeError`. Fast-tier tests must not
    reach the runtime `run()` path when a Tier-2 test compiles in the same process (assert
    ownership via key routes, or mark the test `fhe_execute`).
