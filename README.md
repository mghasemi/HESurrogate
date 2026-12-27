<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/brand/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/brand/logo-light.svg">
    <img src="docs/_static/brand/logo-light.svg" alt="HESurrogate" width="440">
  </picture>
</p>

# HESurrogate

[![Docs](https://img.shields.io/badge/docs-hesurrogate.readthedocs.io-blue)](https://hesurrogate.readthedocs.io/en/latest/)
[![CI](https://github.com/mghasemi/HESurrogate/actions/workflows/ci.yml/badge.svg)](https://github.com/mghasemi/HESurrogate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/hesurrogate.svg)](https://pypi.org/project/hesurrogate/)
[![Concrete ML 1.9.0](https://img.shields.io/badge/concrete--ml-1.9.0-informational)](https://github.com/zama-ai/concrete-ml)

**Product page:** <https://sksurrogate.com/hesurrogate/> · **Documentation:** <https://hesurrogate.readthedocs.io/en/latest/>

**A Concrete-ecosystem analogue of [SKSurrogate](https://github.com/mghasemi/sksurrogate) for
privacy-preserving AutoML and surrogate optimization.**

HESurrogate keeps SKSurrogate's optimization core — surrogate-assisted hyperparameter search
(`SurrogateRandomCV`), evolutionary pipeline search (`EOA`/`AML`), reproducible model packaging
(schema-v2 `ExperimentManifest` and `.hebundle`), and post-hoc diagnostics — and re-targets it at
models that can be compiled to **Fully Homomorphic Encryption** circuits with Zama's
[Concrete](https://github.com/zama-ai/concrete) / [Concrete ML](https://github.com/zama-ai/concrete-ml)
stack.

> **Status: v0.1.0 released** (PyPI `hesurrogate==0.1.0`, Docker Hub `mghasemi/hesurrogate`).
> Phases 0–8 and Federation F0–F6 delivered: the library (search, compilation, bundles,
> explainability, serving runtime, hybrid runtime), the FastAPI control plane (`api/`), the
> React/Vite Web UI (`webui/`, including the Federation page), the MCP server and the
> multi-client federation layer (restricted `.modelcard` import, plaintext aggregation with
> optional one-shot Gaussian DP, client CLI, evaluation-key caching, benchmark snapshot) are
> implemented and tested. Published documentation:
> **<https://hesurrogate.readthedocs.io/en/latest/>**. Two items remain upstream-blocked:
> `linux/arm64` images and TFHE-rs interoperability.

## Why this is not just "SKSurrogate with a different estimator"

FHE imposes hard computational and cryptographic boundaries, so two invariants govern every module
and every future PR:

1. **Plaintext search, simulated evaluation.** The outer surrogate optimizer and the evolutionary
   search run in plaintext. Candidate models are scored through Concrete ML's simulation mode
   (`fhe="simulate"` / Virtual Library), which reproduces quantization loss and Programmable
   Bootstrapping (PBS) noise *without* paying encrypted-execution latency during cross-validation.
2. **Strict client/server split.** A pipeline is partitioned at the FHE boundary into a
   `client_preprocessor` (all steps `pipeline[:-1]`, arbitrary scikit-learn) and an `fhe_estimator`
   (`pipeline[-1]`, compilable by Concrete ML). Nothing else may cross the boundary; the server never
   sees plaintext features.

Deliberately excluded from the server runtime: live drift monitoring on encrypted traffic, encrypted
general retraining, heterogeneous stacking ensembles, and recursive encrypted forecasting.

## Quick start

HESurrogate is published on PyPI (`hesurrogate` 0.1.0) and as a `linux/amd64` Docker image
(`mghasemi/hesurrogate`). CPython 3.11 is the reference interpreter: `concrete-ml 1.9.0`
requires `>=3.8.1,<3.13`.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python hesurrogate==0.1.0
```

For development, install from a source checkout instead:

```bash
git clone https://github.com/mghasemi/HESurrogate.git
cd HESurrogate
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
# Lean CPU-only torch: the default torch==2.3.1 wheel is the CUDA build and drags in ~2.8 GB
# of nvidia-* packages that PBS execution never touches. The CPU wheel is equivalent for
# Concrete ML and cuts the venv from ~6.2 GB to ~2.2 GB.
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu \
    --reinstall-package torch torch==2.3.1
uv pip install --python .venv/bin/python -e . --no-deps
```

Partition a pipeline at the FHE boundary — plaintext transformers on the client, one compilable
estimator on the server:

```python
from sklearn.preprocessing import StandardScaler
from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline

pipe = SplitFHEPipeline([
    ("scaler", StandardScaler()),                                     # client, plaintext
    ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4)), # server, FHE
])

pipe.fit(X_train, y_train)
pipe.predict_clear(X_test)            # quantized graph executed with FHE disabled
circuit = pipe.compile(X_calibration) # lower the quantized op-graph; needs binutils (ld)
pipe.predict_simulate(X_test)         # compiled circuit with simulated PBS noise, no encryption
pipe.predict(X_test, fhe="execute")   # real ciphertexts (after circuit.keygen())
pipe.fhe_summary()                    # JSON-safe telemetry: bits, p_error, calibration fingerprint
```

Design choices that are deliberate, not incidental:

- **`predict()` is plaintext by default** (sklearn semantics). Simulated and encrypted numbers must
  be requested explicitly, because they are different claims.
- **`predict_simulate`/`predict_fhe` refuse to run before `compile()`**, with an error that names the
  fix — simulation replays the compiled circuit.
- **The boundary is validated before fitting**: a plain scikit-learn estimator as the terminal step,
  a predictor in the middle, a `passthrough` step, or a Concrete ML estimator in a non-terminal
  position each raise `FHEBoundaryError` with the reason. `check_fhe_compatibility()` returns the same
  findings as a list so the search can penalise a candidate instead of crashing.
- **`compile()` records provenance**: SHA-256 of the transformed calibration inputset, its row count
  and the real `compile()` kwargs — the raw material for the bundle manifest.
- **It warns when the calibration inputset is degenerate** (fewer than 20 rows, or a feature that is
  constant across it), because those are the two classic causes of silent integer overflow at
  inference time.

### What is in the box

| Area | What it gives you | Guide |
| :--- | :--- | :--- |
| **FHE-aware search** | estimator allow-list with structural FHE contract, FHE search space, simulation-scored CV, circuit profile + objective, `FHESurrogateSearch` / `FHEAML` | [`docs/guides/fhe-aware-search.md`](docs/guides/fhe-aware-search.md) |
| **Compilation & verification** | calibration inputset, compile provenance, plaintext / simulated / encrypted decision gate with two keygens | [`docs/guides/compiling-and-verification.md`](docs/guides/compiling-and-verification.md) |
| **Bundles & registry** | `.hebundle` (client.zip, server.zip, preprocessor, manifest, SHA-256), recompilation hook, architecture-blocked promotion | [`docs/guides/bundles-and-registry.md`](docs/guides/bundles-and-registry.md) |
| **Serving runtime** | client crypto SDK, server FHE runtime, framed ciphertext protocol, FastAPI host, hybrid multi-segment runtime with key policy | [`docs/guides/serving.md`](docs/guides/serving.md) · [`docs/guides/hybrid-models.md`](docs/guides/hybrid-models.md) |
| **Crypto backends** | `CryptoBackend`/`KeyPolicy` abstraction, Concrete ML single-key TFHE adapter, OpenFHE threshold CKKS/BFV DKG + encrypted aggregation + collective decryption | [`docs/guides/backends.md`](docs/guides/backends.md) |
| **Explainability** | simulation-backed permutation importance, PDP/ALE, Sobol/Morris/δ sensitivity, conformal intervals, float-vs-simulated fidelity reports | [`docs/guides/explainability.md`](docs/guides/explainability.md) |
| **Federation** | restricted `.modelcard` import, plaintext aggregation + opt-in one-shot Gaussian DP, OpenFHE threshold-encrypted aggregation (DKG, encrypted weighted average, collective decryption), client CLI, `.hepayloads`, evaluation-key caching | [`docs/guides/multi-client.md`](docs/guides/multi-client.md) |
| **Control plane + Web UI** | FastAPI control plane (datasets/EDA, search jobs, compile, gates, registry, keys, inference, projects), React/Vite SPA, cohort EDA pages | [`docs/api-design.md`](docs/api-design.md) · [`docs/webui-design.md`](docs/webui-design.md) |
| **Interoperability (experimental, non-gating)** | Rust crate export (built + executed against simulation) and the TFHE-rs radix-format gate (compiles; execution blocked upstream); both carry the `experimental` marker and are excluded from release CI | [`docs/guides/interoperability.md`](docs/guides/interoperability.md) |

### Running code (important on this machine)

The interactive shell can leak a `PYTHONPATH` pointing at another Python environment, which
shadows the project venv. Invoke the interpreter directly with `PYTHONPATH` cleared:

```bash
env -u PYTHONPATH ./.venv/bin/python -m pytest -q
env -u PYTHONPATH ./.venv/bin/jupyter lab        # example notebooks
```

## Environment

| Item | Value |
| :--- | :--- |
| Reference interpreter | **CPython 3.11.15** (uv-managed) |
| Virtual environment | `.venv/` at the repository root (git-ignored) |
| `concrete-ml` | `1.9.0` (declares `requires_python >=3.8.1,<3.13`) |
| `concrete-python` | `2.10.0` |
| Wheel platform | **`linux/amd64`** (`manylinux_2_28_x86_64` only — see below) |
| Host tested | Ubuntu, glibc 2.39, x86_64 |
| `.venv` size | **2.2 GB** (with the CPU-only torch wheel) |

`requirements.lock.txt` is the exact transitive freeze of the environment that Phase 0 was verified
against; `requirements-dev.txt` is the human-maintained tier set. Reproduce a byte-identical
environment with:

```bash
uv pip install --python .venv/bin/python -r requirements.lock.txt
```

### Verified API facts (measured on the pinned stack)

Measured on `concrete-ml 1.9.0` / `concrete-python 2.10.0`, not assumed:

| Common assumption | What the code actually does |
| :--- | :--- |
| "evaluate candidates with `fhe="simulate"` without compiling" | `fhe="simulate"` replays the **compiled** circuit (`fhe_circuit.simulate`); it raises `AttributeError: ... is not compiled` otherwise. Compiling a 4-feature logistic regression takes **0.05 s**, so Tier 1 compiles *small* models and only expensive compiles are gated. |
| circuit profiler reads a `max_bit_width` property | it is a **method**: `circuit.graph.maximum_integer_bit_width()` |
| `concrete.__version__` | does not exist — use `importlib.metadata.version("concrete-python")` |
| Virtual Library as a separate execution backend | `use_virtual_lib` is gone from the 1.x `Configuration`; simulation *is* the compiled-circuit interpreter. `Configuration` still exposes `p_error`, `global_p_error`, `detect_overflow_in_simulation`, `security_level`, `use_gpu` — the parameters the FHE search space samples over. |
| "`compile()` is pure Python" | it shells out to the system linker: without `binutils` it dies with `RuntimeError: Can't emit artifacts: ... sh: 1: ld: not found`. Any machine or image that **compiles** needs `ld`. |
| "`n_bits` is the bit-width knob" | only for linear/tree models. Quantised neural networks **reject** `n_bits` (`ValueError`) and take `module__n_w_bits` / `module__n_a_bits` / `module__n_accum_bits`; the catalogue records which names each estimator uses (`bit_width_params`). |
| "`rounding_threshold_bits` is a universal compile knob" | **`concrete.ml.sklearn` estimators do not accept it.** Their `compile()` signature is `configuration, ciphertext_format, artifacts, show_mlir, p_error, global_p_error, verbose, device` — no rounding parameter. The knob exists only on `concrete.ml.torch.compile` helpers (torch/Brevitas/ONNX adapters), so the default FHE search space samples `fhe_rounding_bits` as `(None,)`; `SplitFHEPipeline.compile` refuses it for sklearn terminals with that explanation instead of raising a `TypeError` from inside Concrete. |
| "`KNeighborsClassifier` is FHE-compatible" | it compiles to nothing on this stack: `RuntimeError: NoParametersFound` at `n_bits` 4/6, "function cannot be compiled" at 8. Excluded from the catalogue with that evidence, and a test pins the exclusion. |

## Run the control plane

```bash
uv pip install --python .venv/bin/python -r requirements-api.txt
env -u PYTHONPATH ./.venv/bin/python -m uvicorn api.main:create_app --factory --port 8013
# or the whole stack, with a /data volume and readiness healthcheck:
docker compose -f docker/docker-compose.yml up hesurrogate-api
# or the published linux/amd64 image (Web UI + API + serving on :8013):
docker run -d --name hesurrogate -p 8013:8013 -v hesurrogate-data:/data mghasemi/hesurrogate:latest
```

State lives under one root (`HESURROGATE_API_HOME`, default `./var/hesurrogate-api`):
`datasets/ jobs/ logs/ bundles/ keys/ registry/ projects/ reports/ checkpoints/ auth/ audit/`.
The API is a **host application** (`api/`, not packaged in the wheel) with two planes:

* **control plane** — datasets + tiered EDA, multi-dataset cohort EDA (compare, linkage,
  cohort report), FHE-aware search jobs, compilation, bundle inspection, evaluation/
  explainability, quality gates, architecture-gated registry, research projects. Plaintext
  search, `fhe="simulate"` scoring.
* **serving plane** — `client-specs` + stored public evaluation keys + `predict-fhe` over
  serialized ciphertexts. No route parses a feature row, and the client keeps the secret key.

Authentication is opt-in: unset for a localhost instance, or `HESURROGATE_REQUIRE_AUTH=1`
with an account / `HESURROGATE_API_KEY` for anything reachable from another machine. Design
rationale, the measured cost of each step and the honest gaps:
[`docs/api-design.md`](docs/api-design.md).

The React/Vite Web UI lives in `webui/`: in development run `cd webui && npm ci && npm run dev`
(port 5174, proxying `/api` to :8013); for production run `npm run build` and the control plane
serves `webui/dist` from :8013. Design and measurements:
[`docs/webui-design.md`](docs/webui-design.md).

## Documentation

Full documentation, published on Read the Docs:
**<https://hesurrogate.readthedocs.io/en/latest/>**

The Sphinx source lives in `docs/` (MyST Markdown; `-W` makes warnings fatal):

```bash
env -u PYTHONPATH ./.venv/bin/python -m pip install -r requirements-docs.txt
env -u PYTHONPATH ./.venv/bin/python -m sphinx -b html -W --keep-going docs docs/_build/html
```

| Page | Covers |
| :--- | :--- |
| [`docs/architecture.md`](docs/architecture.md) | invariants, FHE boundary, the three claims, test tiers |
| [`docs/guides/installation.md`](docs/guides/installation.md) | setting up CPython 3.11 and the pinned FHE stack, dependency tiers, Docker, troubleshooting |
| [`docs/guides/estimators-and-pipelines.md`](docs/guides/estimators-and-pipelines.md) | estimator catalogue, `SplitFHEPipeline`, prediction modes, torch/Brevitas/ONNX adapters |
| [`docs/guides/fhe-aware-search.md`](docs/guides/fhe-aware-search.md) | FHE-aware search space, circuit profiler, objective, penalties |
| [`docs/guides/compiling-and-verification.md`](docs/guides/compiling-and-verification.md) | calibration, compilation, verification gate |
| [`docs/guides/bundles-and-registry.md`](docs/guides/bundles-and-registry.md) | `.hebundle` layout, provenance, recompilation, architecture-gated registry |
| [`docs/guides/serving.md`](docs/guides/serving.md) | client SDK, FHE runtime, wire format, control plane, refused workflows |
| [`docs/guides/backends.md`](docs/guides/backends.md) | `CryptoBackend` interface, shared `KeyPolicy`, Concrete ML adapter, OpenFHE threshold CKKS/BFV backend |
| [`docs/guides/hybrid-models.md`](docs/guides/hybrid-models.md) | hybrid multi-segment models, bundles, runtime and key policy |
| [`docs/guides/explainability.md`](docs/guides/explainability.md) | simulated explainability, sensitivity, conformal intervals, fidelity reports |
| [`docs/guides/interoperability.md`](docs/guides/interoperability.md) | Rust export and the TFHE-rs version gate (experimental, non-gating) |
| [`docs/guides/examples-and-benchmarks.md`](docs/guides/examples-and-benchmarks.md) | example notebooks, benchmark suite, the pre-registered Honest FHE Benchmark protocol, building the docs |
| [`docs/guides/honest-benchmark.md`](docs/guides/honest-benchmark.md) | measured Honest FHE Benchmark results (Zenodo DOI `10.5281/zenodo.25669296`): paired accuracy/R², Pareto frontier, simulation-vs-execution divergence, negative results |
| [`docs/federation-design.md`](docs/federation-design.md) | federation: trust model, `.modelcard` import, aggregation + DP, client CLI, serving measurements, gaps |
| [`docs/api-design.md`](docs/api-design.md) | control plane + serving plane layers, client flow, measurements, gaps |
| [`docs/guides/cohort-eda.md`](docs/guides/cohort-eda.md) | multi-dataset cohort EDA: compare, linkage, cohort reports (API + Web UI), method contracts, caveats |
| [`docs/guides/multi-client.md`](docs/guides/multi-client.md) | end-to-end federation walkthrough: model cards → aggregate/DP → compile → gates → promote → client CLI/keys/inference, failure modes |
| [`docs/webui-design.md`](docs/webui-design.md) | React/Vite SPA: page map, cohort-EDA pages, Federation page, tests, Docker |
| [`docs/deployment.md`](docs/deployment.md) | operator guide, artifacts, keys, routes, gates, exclusions |
| [`docs/migration-from-sksurrogate.md`](docs/migration-from-sksurrogate.md) | porting a SKSurrogate task and what cannot migrate |
| [`docs/notebooks.md`](docs/notebooks.md) | the three executed example notebooks |
| [`docs/docs-guide.md`](docs/docs-guide.md) | contributing to the documentation set |

## Dependency tiers

| File | Contents | Who needs it |
| :--- | :--- | :--- |
| `requirements-core.txt` | `concrete-ml==1.9.0`, `concrete-python==2.10.0`, `numpy==1.26.4`, `pandas==2.0.3`, `scikit-learn==1.5.0`, `scipy`, `joblib`, `cloudpickle`, `requests` | `pip install hesurrogate` |
| `requirements-extras.txt` | SALib, eli5, matplotlib, category-encoders, tqdm | explainability / sensitivity / plots |
| `requirements-api.txt` | FastAPI, uvicorn, python-multipart | control plane (`api/`), web UI |
| `requirements-dev.txt` | all of the above + pytest, xdist, httpx, pygments, ruff | contributors, CI, Docker |
| `requirements.txt` | umbrella `-r` include of the dev tier | convenience |
| `requirements.lock.txt` | full transitive freeze (generated) | exact reproduction |

**Note on the `[torch]` and `[onnx]` extras:** `concrete-ml` 1.9.0 hard-requires
`torch==2.3.1`, `onnx==1.17.0`, `onnxruntime==1.18`, `brevitas==0.10.2`, `skorch==0.11.0` and
`hummingbird-ml`. Those extras therefore collapse into the core install; `pyproject.toml` keeps them
as documented no-ops so downstream `pip install "hesurrogate[torch]"` stays valid if upstream
unbundles them.

### Architecture constraint (read before designing the registry)

`concrete-python` publishes, for Linux, **x86_64 `manylinux_2_28` wheels only** (macOS also gets
arm64 wheels; Linux arm64 does not). A compiled `server.zip` is architecture-specific, so on this
machine every artifact targets `linux/amd64`. Producing `linux/arm64` circuits requires the
`zamaorg/concrete-ml` Docker image on an arm64 host — that is why the manifest carries `os` / `arch`
metadata and why `HEModelRegistry` blocks promoting an artifact across architectures.

## Repository layout

```
hesurrogate/
├── core/        SplitFHEPipeline, FHE search space, simulation-scored CV, circuit objective
├── adapters/    estimator catalogue + FHE contract, torch/Brevitas/ONNX, hybrid, TFHE-rs gate
├── compiler/    inputset calibration, compilation, split and hybrid verification stages
├── bundle/      HEModelBundle, schema-v2 manifest, HEModelRegistry, Rust crate export
├── explain/     simulation-backed explainability, sensitivity, conformal, fidelity, reports
├── runtime/     client crypto SDK, server FHE runtime, hybrid runtime, wire protocol
├── federation/  restricted .modelcard import, aggregation + DP, client CLI, .hepayloads
├── control/     experiment runner, bundle-fidelity helper, subprocess compile hop
└── serve_fhe.py single-bundle standalone server
api/             control plane (FastAPI host app, not packaged)
webui/           React/Vite control-plane SPA (legacy Phase-6 dashboard in webui/legacy/)
hesurrogate_mcp/ MCP server: local tools + HTTP-backed control-plane tools
tests/           Tier-1 (simulate) + Tier-2 (encrypted execution) suites
docker/          Dockerfile (runtime + dev targets), compose, architecture notes
```

## Testing: two tiers

| Tier | Trigger | Scope | Workflow |
| :--- | :--- | :--- | :--- |
| **1 — fast** | every push / PR | search loops, pipeline splitting, manifest serialization, `fhe="simulate"` scoring | `.github/workflows/ci.yml` |
| **2 — nightly** | `cron 03:17Z` + manual | real `model.compile()`, key generation, `fhe="execute"` on `N_TEST_FHE = 1..5`, simulation-vs-encrypted bit-exactness | `.github/workflows/fhe-nightly.yml` |

Tier-2 tests are opt-in by marker: `pytest -m "not fhe_compile and not fhe_execute"` runs Tier 1.

```bash
env -u PYTHONPATH ./.venv/bin/python -m pytest -q                                    # Tier 1 (509 tests)
env -u PYTHONPATH ./.venv/bin/python -m pytest -m "fhe_compile or fhe_execute"       # Tier 2 (18 tests)
```

## Local-only reference material

Two artifacts live in the checkout but are **deliberately git-ignored** (see `.gitignore`):

| Path | What it is |
| :--- | :--- |
| `hesurrogate_implementation_plan.md` | the canonical, phased implementation spec (this repository's roadmap) |
| `ConcreteDocs/` | the Concrete / Concrete ML / TFHE-rs / XGBoost / Zama-protocol reference corpus (9 markdown volumes + 5 PDFs) |

Read them from disk; do not expect them in a clone. `AGENTS.md` records the same paths for agents.

## Roadmap

The library, control plane, Web UI, MCP server and federation layer are delivered. Two items
remain upstream-blocked: `linux/arm64` images and TFHE-rs interoperability.

## License

MIT — same licence as the sibling SKSurrogate project. Concrete ML itself is Apache-2.0 and is used
as an unmodified dependency.
