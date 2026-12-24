# Architecture and invariants

These are the rules the code is built to satisfy. They are short on purpose: every
module docstring and design note assumes them, so they live in one page.

## 1. Plaintext search, simulated evaluation

Optimisation, cross-validation, acquisition and scoring run in plaintext on the
development host. Candidate models are compiled and scored with `fhe="simulate"`
(the Virtual Library), which replays the compiled circuit so quantisation loss and PBS
noise are visible at plaintext speed.

The outer surrogate (GPR/KRR/SVR) and the SciPy acquisition solver never touch a circuit.

## 2. Strict client/server split

```
client side (plaintext, holds the private key)      server side (FHE circuit)
──────────────────────────────────────────────      ────────────────────────
pipeline[:-1]  → imputers, scalers, encoders   →    pipeline[-1] → compiled circuit
client_preprocessor                                 fhe_estimator
```

`SplitFHEPipeline` makes this a checked contract rather than a convention: the terminal
step must satisfy the compilability contract (`fit`, `compile`, `predict(..., fhe=...)`,
`is_compiled`, `fhe_circuit`), and no other step may be a transformer-less predictor.
The server never receives plaintext features.

## 3. Never conflate the three claims

| mode | what it is | what it is not |
| :--- | :--- | :--- |
| `fhe="disable"` / `predict_clear` | the unquantised model in plaintext | not what the server computes |
| `fhe="simulate"` / `predict_simulate` | the compiled circuit replayed without encryption | not an encrypted execution, and its agreement with one is not guaranteed |
| `fhe="execute"` / `predict_fhe` | real TFHE evaluation under keys | still not a proof of cryptographic correctness, only of this circuit on these rows |

Every number HESurrogate reports names its mode. Measured on this stack, a 4→8→2 MLP with
`rounding_threshold_bits` gave `max |sim − exec|` = 0.000, 5.2e-2, 0.000 on three
consecutive runs of identical code and seed — the divergence rides on per-compile key and
PBS-table randomness. That is why the verification gate compares **decisions** plus a tolerance
over **at least two keygens**, and why `assert_array_equal` on outputs is only legitimate
where exactness was observed.

## 4. Nothing runs on the server that cannot run in a circuit

Excluded by design: server-side live drift monitoring, encrypted general retraining,
heterogeneous stacking ensembles, recursive encrypted forecasting. Monitoring and auditing
belong to optional **client-side** hooks.

Estimator families that cannot compile are excluded with evidence, not silently dropped —
`hesurrogate.adapters.catalog.EXCLUDED_ESTIMATORS` records the failing call for each.

## 5. Provenance is part of the artifact

A tuned model is not a deployable artifact. Between the two sit the circuit's input
bounds, its cryptographic parameters and its measured agreement with simulation:

* `FHECompilerStage.calibrate` reports the transformed inputset's bounds and its coverage
  against a reference distribution;
* `compile` records the inputset's SHA-256 fingerprint and the circuit profile;
* `verify` compares plaintext, simulated and (opt-in) encrypted predictions;
* `HEModelBundle` stores all of that in a schema-v2 manifest beside per-artifact SHA-256
  checksums, and `HEModelRegistry` refuses to promote a circuit compiled for another
  `os`/`arch`/`device`.

## 6. Federation is a plaintext coordinator plane

The multi-client ecosystem (phases F0–F6) adds a **restricted model interchange and aggregation**
layer without changing the serving invariant. Parties train locally and export a restricted
`.modelcard` (JSON + `.npz`, no pickle/joblib); the coordinator — a **plaintext trust boundary**
— validates cards, aggregates them (`mean`/`sample_weighted` for linear/torch_state,
`forest_union` for trees, with optional one-shot Gaussian DP on the released averaged
parameters), compiles the draft through the normal bundle stage and registers it with
`configuration.federation` provenance. One key-agnostic `server.zip` then serves any number of
clients, each with its own key pair: the server receives ciphertexts and public evaluation keys
only, and the private key never leaves a client. There is no encrypted training, no
multi-key/threshold FHE, no secure aggregation, no encrypted linkage/PSI, and no browser
encryption. The design record is `docs/federation-design.md`; the operator/client walkthrough
is `docs/guides/multi-client.md`.

## Testing tiers

| tier | command | allowed to touch |
| :--- | :--- | :--- |
| 1 — every PR | `pytest -m "not fhe_compile and not fhe_execute"` | plaintext fit, **small** `compile()`, `fhe="simulate"`, manifests |
| 2 — nightly | `pytest -m "fhe_compile or fhe_execute"` | expensive compile, keygen, `fhe="execute"`, simulation-vs-encrypted checks |

Tier 1 does compile small circuits — simulation replays a compiled circuit on
concrete-ml 1.9, so "no compilation in fast CI" is not an option. Anything whose compile
takes more than a few seconds carries `fhe_compile`; anything calling `keygen()` or
`fhe="execute"` carries `fhe_execute`.

## The package layout

| package | contents |
| :--- | :--- |
| `hesurrogate.core` | search space, simulation-scored CV, circuit profile + objective, `SurrogateRandomCV` extension, `SplitFHEPipeline` |
| `hesurrogate.adapters` | the `concrete.ml.sklearn` catalogue, the torch/Brevitas/ONNX adapters, the hybrid model, the TFHE-rs radix gate |
| `hesurrogate.compiler` | calibration, compilation, the split and hybrid verification gates |
| `hesurrogate.bundle` | `.hebundle` / `.hybridbundle` packaging, schema-v2 manifest provenance, architecture-gated registry, Rust-crate export |
| `hesurrogate.explain` | the single `fhe=` funnel, importance, ALE, Sobol/Morris sensitivity, conformal, nested CV, fidelity, reports |
| `hesurrogate.federation` | restricted `.modelcard` interchange, plaintext aggregation + optional one-shot Gaussian DP, client CLI |
| `hesurrogate.runtime` | client crypto SDK, server FHE runtime, hybrid server and its key policy, the wire protocol |
| `hesurrogate.serve_fhe` | the one-bundle standalone server (`serve_fhe`, `create_app`) — the FHE analogue of SKSurrogate's `serve` |
| `hesurrogate.control` | the in-process experiment/evaluation runner and the subprocess hop used by anything that compiles |
| `hesurrogate_mcp` | MCP tools: local artifacts, plus HTTP tools that drive a running control plane |

Two things sit *outside* the importable package on purpose:

| directory | why it is not a package |
| :--- | :--- |
| `api/` | the FastAPI **host application** (`pip install ".[api]"`, then `uvicorn api.main:create_app --factory`). It depends on `hesurrogate`, never the other way round, and it is documented on the [API design page](api-design.md) plus the OpenAPI document it serves. |
| `webui/` | the React + Vite control-plane SPA (documented in the [Web UI design page](webui-design.md)); the legacy single-file Phase-6 dashboard stays at `webui/legacy/index.html` as the no-build fallback. Nothing in it ships in the wheel. |
| `benchmarks/`, `notebooks/` | measurement scripts and executed example notebooks; none of them ships in the wheel |

`import hesurrogate` imports neither `concrete` nor `torch`; CI fails the build if that
changes, so manifest/registry tooling works on machines without a compiled-concrete wheel.
