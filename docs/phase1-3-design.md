# Phase 1.3 — PyTorch, Brevitas-QAT and ONNX adapters

Implementation design for `hesurrogate_implementation_plan.md` §2 Phase 1.3.
Status: **landed.** Code: `hesurrogate/adapters/neural.py`;
tests: `tests/adapters/test_neural.py` (15 fast, 1 Tier-2).

## What the adapters are for

The sklearn catalogue covers `concrete.ml.sklearn` and nothing else. Three other routes
into a circuit exist on concrete-ml 1.9, and each has a different quantisation story:

| adapter | compiles with | bits decided by |
| :--- | :--- | :--- |
| `TorchPTQAdapter` | `compile_torch_model` | post-training quantisation on a calibrated inputset |
| `BrevitasQATClassifier` / `BrevitasQATRegressor` | `compile_brevitas_qat_model` | the Brevitas layers, chosen during training |
| `ONNXFHEAdapter` | `compile_onnx_model` | post-training quantisation of the ONNX graph |

All four are ordinary scikit-learn estimators **and** satisfy the terminal contract
`check_fhe_estimator` enforces (`fit`, `compile`, `predict(..., fhe=...)`, `is_compiled`,
`fhe_circuit`), so they drop into `SplitFHEPipeline` exactly like a catalogue estimator.

## The reason this closes a Phase 2 gap

`rounding_threshold_bits` — accumulator rounding, the knob that makes deep networks and
tree ensembles compile at all — **does not exist** on `concrete.ml.sklearn`'s `compile()`.
It exists on the three `compile_*` helpers, so adapter-backed pipelines are the only ones
for which `FHEParameterSpace.rounding_bits` can be widened honestly:

```python
space = FHEParameterSpace.for_adapters()      # rounding_bits = (None, 4, 6)
fhe_domains(space)["fhe_rounding_bits"].items # [None, 4, 6]
FHEParameterSpace().rounding_bits             # (None,) — the sklearn default stays narrow
```

`SplitFHEPipeline.supports_rounding_threshold_bits()` now answers `True` for these
terminals and `False` for every catalogue estimator, verified in the tests rather than
assumed.

## API drift measured on concrete-ml 1.9

| plan text | reality on 1.9 | handling |
| :--- | :--- | :--- |
| `compile_brevitas_qat_model(..., import_qat=True)` | **no `import_qat` parameter** | the adapter never sends it; a test asserts the signature so a future bump is noticed |
| `compile_onnx_model(model, X)` | asserts **opset 14 exactly** (`ONNX version must be 14 but it is 13`) | the adapter reads the opset and raises with the fix (`opset_version=14`) |
| `HybridFHEModel` support | it has `compile_model`/`forward`/`init_client` and a **server address**, and no `compile`/`fhe_circuit` | rejected with the Phase 6 reason and recorded in `EXCLUDED_ESTIMATORS` |
| `torch.onnx.export` batch dimension | exports without `dynamic_axes` pin batch = 1 | the ONNX plaintext path feeds the session in chunks of the declared size |

The hybrid decision deserves its own line: a hybrid model splits **one** network into
several FHE segments executed through a remote server. The client/server invariant allows
exactly one server-side terminal step, so hybrid execution is a Phase 6 runtime concern
(client SDK + server runtime), not a terminal estimator. P1.3 therefore ships the
single-module adapters and a rejection that says so; the Vikunja record carries the same
wording.

## Three modes, three claims

`predict(X)` / `predict(X, fhe="disable")` runs the **unquantised** model — the torch module,
or an ONNX Runtime session for the ONNX adapter (never a torch re-implementation that could
disagree with the graph). `fhe="simulate"` replays the compiled circuit; `fhe="execute"`
runs encrypted inference. `SplitFHEPipeline` exposes them as `predict_clear` /
`predict_simulate` / `predict_fhe`; asking for `simulate` before `compile` raises with the
fix.

Classification vs regression is resolved per fit: the QAT subclasses pin it, and the generic
adapters take `task="auto" | "classifier" | "regressor"` — `auto` reads the target dtype
(integer labels with more than one class ⇒ classifier) and is documented as a heuristic
because it is one.

## Measured on this host (4 features, 80 rows, `standardize` → circuit)

| adapter | compile | max int. bit width | PBS | clear → simulated accuracy |
| :--- | ---: | ---: | ---: | :--- |
| `TorchPTQAdapter` (MLP 4→8→2, n_bits=6) | 0.68 s | 12–13 | 8 | 0.60 → 0.61 |
| `BrevitasQATClassifier` (4→8→2, n_bits=4, rounding 4/approximate) | 0.15 s | 8 | 8 | 0.975 → 0.975 |
| `ONNXFHEAdapter` (same MLP, opset 14, n_bits=6) | 0.67 s | 12 | 8 | agrees with plaintext on ≥ 90 % of rows |
| `BrevitasQATRegressor` (3 features, y ≈ 2x₀ − x₁) | 0.2 s | >0 | >0 | float R² 0.9726, simulated R² 0.9726 |

Encrypted inference for a PBS-bearing MLP costs ~16 s for keygen on this host, so the
`fhe_execute` test uses N = 2 rows and asserts decision equality with simulation.

## Deliberate non-goals

* No training loop for PTQ/ONNX: those models arrive trained. `fit` records the feature
  width and switches the module to `eval()`; it never re-trains, which would silently change
  the model a caller handed us.
* No Keras/TensorFlow importer: the plan's "via ONNX" route is what the ONNX adapter
  provides; adding a TF dependency to convert on the fly is a Phase 8 packaging question.
* No encrypted-path benchmark claims: compile seconds are development-cost measurements,
  not serving latency.
