# HESurrogate

**An FHE-aware analogue of SKSurrogate**: surrogate-assisted hyperparameter search and
reproducible packaging for models that **Concrete ML** can compile to Fully Homomorphic
Encryption circuits.

HESurrogate keeps SKSurrogate's optimisation core — surrogate-assisted random search,
`EOA`/`AML` pipeline evolution, schema-v2 manifests, bundles, diagnostics — and re-targets
it at the one thing a plain `sklearn` search cannot give you: a model whose inference runs
on an encrypted server without the server ever seeing the features.

```{toctree}
:hidden:
:maxdepth: 2

architecture
deployment
migration-from-sksurrogate
notebooks
api-design
guides/installation
guides/estimators-and-pipelines
guides/fhe-aware-search
guides/compiling-and-verification
guides/bundles-and-registry
guides/serving
guides/backends
guides/hybrid-models
guides/explainability
guides/interoperability
guides/examples-and-benchmarks
guides/honest-benchmark
guides/cohort-eda
guides/multi-client
federation-design
webui-design
api/index
docs-guide
```

## What makes this different from "SKSurrogate with another estimator"

FHE does not merely slow a model down; it changes what is computable.

* **Quantisation is not a rounding detail.** Inputs and weights become integers, and the
  accumulator's bit-width is a hard budget. A search that ignores it optimises a model that
  will not compile.
* **Programmable bootstrapping is not free.** A tree's comparison chain is a sequence of
  PBS operations; a deeper ensemble is a larger circuit with a larger error budget.
* **The pipeline splits at the boundary.** Preprocessing stays on the client in plaintext;
  only the terminal estimator becomes a circuit. Nothing else may cross.
* **Simulation is not encryption.** `fhe="simulate"` replays the compiled circuit; it is not
  an encrypted execution. Every number HESurrogate reports says which of the three it is.

## Quick start

```bash
# CPython 3.11 is required: concrete-ml 1.9 declares >=3.8.1,<3.13
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e . --no-deps
```

Fit, compile, and see the two different claims:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline

X = np.vstack([np.random.default_rng(0).normal(0, 1, (40, 4)),
               np.random.default_rng(1).normal(3, 1, (40, 4))])
y = np.array([0] * 40 + [1] * 40)

pipeline = SplitFHEPipeline(
    [
        ("scaler", StandardScaler()),
        ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)),
    ]
).fit(X, y)

clear = pipeline.predict_clear(X)        # plaintext, unquantised
pipeline.compile(X)                      # calibration inputset -> circuit
simulated = pipeline.predict_simulate(X)  # quantised + PBS noise, still not encrypted
print(pipeline.fhe_summary()["max_integer_bit_width"])
```

Search over the FHE half of the space, with circuit budgets enforced:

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

Turn the tuned model into a verified, packageable artifact:

```python
from hesurrogate.compiler import FHECompilerStage
from hesurrogate.bundle import HEModelBundle, load_he_bundle, save_he_bundle

stage_result = FHECompilerStage().run(pipeline, X, X[:3], reference=X)
assert stage_result.passed

save_he_bundle(HEModelBundle(pipeline=pipeline, task_name="toy", stage=stage_result),
               "build/toy.hebundle")
loaded = load_he_bundle("build/toy.hebundle")     # checksums verified, circuit not loaded
```

## Control plane and Web UI

```bash
uv pip install --python .venv/bin/python -r requirements-api.txt
env -u PYTHONPATH ./.venv/bin/python -m uvicorn api.main:create_app --factory --port 8013
cd webui && npm ci && npm run dev     # :5174, proxies /api to :8013
```

The API has a plaintext control plane and a zero-trust serving plane: design, decisions and
measured numbers in {doc}`api-design`, the operator checklist in {doc}`deployment`. The
React/Vite SPA is documented per phase in {doc}`webui-design`. Porting an existing SKSurrogate
task: {doc}`migration-from-sksurrogate`.

## Where to read next

| Page | What it answers |
| :--- | :--- |
| {doc}`architecture` | the invariants, the client/server boundary, the three claims, test tiers |
| {doc}`guides/installation` | setting up CPython 3.11 and the pinned FHE stack, dependency tiers, Docker, troubleshooting |
| {doc}`guides/estimators-and-pipelines` | the estimator catalogue, `SplitFHEPipeline`, three prediction modes, torch/Brevitas/ONNX adapters |
| {doc}`guides/fhe-aware-search` | searching the FHE parameter space, profiling circuits, budgets and penalties |
| {doc}`guides/compiling-and-verification` | calibration coverage, compilation, the verification gate |
| {doc}`guides/bundles-and-registry` | `.hebundle` layout, provenance, recompilation, the architecture-gated registry |
| {doc}`guides/serving` | client SDK, FHE server runtime, wire format, control plane, refused workflows |
| {doc}`guides/hybrid-models` | hybrid pipelines: per-segment circuits, `.hybridbundle`, client loading, runtime and key policy |
| {doc}`guides/explainability` | simulated explainability, sensitivity, conformal intervals, fidelity reports |
| {doc}`guides/interoperability` | MLIR/Rust export and the TFHE-rs version gate (experimental, non-gating) |
| {doc}`guides/examples-and-benchmarks` | example notebooks, benchmark suite, Honest FHE Benchmark protocol, building the docs |
| {doc}`guides/honest-benchmark` | measured Honest FHE Benchmark results: paired accuracy/R², frontier, simulation-vs-execution divergence, negative results |
| {doc}`federation-design` | federation F0–F6: trust model, `.modelcard` import, aggregation + one-shot DP, client CLI, serving measurements, gaps |
| {doc}`api-design` | control plane + serving plane layers, client workflow, measurements, gaps |
| {doc}`guides/cohort-eda` | how to compare, link and report on multiple datasets (API + Web UI), method contracts and interpretation caveats |
| {doc}`guides/multi-client` | end-to-end federation walkthrough (model cards → aggregate/DP → compile → gates → promote → client CLI/keys/inference), DP guide, failure modes |
| {doc}`webui-design` | React/Vite SPA: page map (P0.1–P9 + the F6.4 Federation page), tests and Docker packaging |
| {doc}`deployment` | artifacts, keys, routes, gates, exclusions, ops notes |
| {doc}`migration-from-sksurrogate` | concept map, porting steps, what cannot migrate |
| {doc}`notebooks` | the three executed example notebooks and their traps |
| {doc}`api/index` | per-module API reference (generated from the docstrings) |
| {doc}`docs-guide` | how to write and build these pages |

## Install tiers

| File | Contents |
| :--- | :--- |
| `requirements-core.txt` | the pinned FHE stack (`concrete-ml==1.9.0`, `concrete-python==2.10.0`, `SKSurrogate`) |
| `requirements-dev.txt` | core + pytest/ruff tooling |
| `requirements-docs.txt` | Sphinx stack + the import surface `autodoc` needs (no FHE binary) |
| `requirements.lock.txt` | the verified transitive freeze |

`concrete-python` ships x86_64 Linux wheels only, so compiled circuits are
`linux/amd64` here; `arm64` is blocked upstream and the registry refuses to promote a
circuit across architectures rather than warning about it.
