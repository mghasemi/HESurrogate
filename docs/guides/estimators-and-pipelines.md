# FHE estimators and split pipelines

A HESurrogate model is a scikit-learn pipeline with **one terminal estimator that can be
compiled to an FHE circuit**. Everything before the terminal step stays on the client in
plaintext; the terminal step becomes the circuit on the server.

## The estimator catalogue

`hesurrogate.adapters` maintains an explicit allow-list of 20 compile-able
`concrete.ml.sklearn` estimators:

```python
from hesurrogate.adapters import get_catalog, get_fhe_estimator, list_fhe_estimators

list_fhe_estimators(family="linear")          # names in a family
catalog = get_catalog()                       # name -> EstimatorInfo (family, tasks, fhe_notes, bit_width_params)

estimator = get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)
```

Each catalogue entry records the family, supported tasks, import path, the circuit
structure observed on the traced op-graph (`fhe_notes`), construction defaults, and the
estimator's own bit-width parameter names (`bit_width_params`):

- `n_bits` for linear and tree estimators;
- `module__n_w_bits`, `module__n_a_bits`, `module__n_accum_bits` for quantised neural
  networks (these reject `n_bits`).

`hesurrogate.adapters.catalog.catalog_table()` prints a readable table of the catalogue.

### What is not supported

Estimators outside the catalogue are rejected with an evidence-backed reason:

- LightGBM, RGF, kernel SVM and Gaussian processes do not exist in `concrete.ml.sklearn`.
- `KNeighborsClassifier` does not compile (`RuntimeError: NoParametersFound` at `n_bits`
  4/6, *function cannot be compiled* at 8).
- `HybridFHEModel` is not a terminal estimator — hybrid models have their own structure
  and runtime (see {doc}`hybrid-models`).

`check_fhe_estimator(obj)` verifies that an object satisfies the terminal contract
(`fit`, `compile`, `predict(..., fhe=...)`, `is_compiled`, `fhe_circuit`) by duck typing.

## SplitFHEPipeline

`SplitFHEPipeline` makes the boundary between client preprocessing and server inference an
explicit, validated contract:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters import get_fhe_estimator
from hesurrogate.core.split import SplitFHEPipeline

X = np.random.default_rng(0).normal(size=(80, 4))
y = np.array([0] * 40 + [1] * 40)

pipeline = SplitFHEPipeline([
    ("scaler", StandardScaler()),
    ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)),
]).fit(X, y)
```

The constructor validates the split before fitting. `pipeline[:-1]` is the plaintext
`client_preprocessor`; `pipeline[-1]` is the `fhe_estimator`. Each of the following raises
`FHEBoundaryError` with an explanation:

- a plain scikit-learn terminal estimator;
- a predictor in a middle position;
- a `passthrough` step;
- a Concrete ML estimator in a non-terminal position.

`check_fhe_compatibility()` returns the same findings as a list, which is how the search
rejects or penalises a candidate instead of crashing.

### Three prediction modes, three claims

| Method | What executes | Claim |
| :--- | :--- | :--- |
| `predict(X)` | plaintext, `fhe="disable"` (default) | no FHE claim |
| `predict_clear(X)` | Concrete ML's **quantised** graph, FHE disabled | quantisation applied, nothing encrypted |
| `predict_simulate(X)` | the compiled circuit replayed in the Virtual Library | quantisation + PBS noise, **not** encryption |
| `predict_fhe(X)` | encrypted TFHE evaluation | the only encrypted claim; requires a keygen |

Calling `predict_simulate` or `predict_fhe` before `compile()` raises an error naming the
missing step.

### Calibration and compilation

```python
pipeline.compile(X)                     # X is the calibration inputset
print(pipeline.fhe_summary())           # JSON-safe telemetry
```

`compile(X_calibration)` transforms the raw rows through the client preprocessor, then
compiles. It records provenance — the SHA-256 of the transformed
inputset, its row count, and the exact compile keyword arguments — available in `fhe_summary()`. It warns when the
calibration inputset is degenerate (fewer than 20 rows, or a feature constant across the
inputset).

Compile options include `p_error` (xor `global_p_error`), `configuration`,
`ciphertext_format`, `device`, and — for adapter terminals only —
`rounding_threshold_bits`. `supports_rounding_threshold_bits()` reports whether the
terminal accepts it; passing it for a catalogue estimator raises a `ValueError` naming where
the option is supported.

## Torch, Brevitas and ONNX adapters

The sklearn catalogue covers `concrete.ml.sklearn` only. Three further routes into a circuit
are provided by `hesurrogate.adapters.neural`, each an ordinary scikit-learn estimator that
satisfies the terminal contract:

| Adapter | Compiles with | Bits decided by |
| :--- | :--- | :--- |
| `TorchPTQAdapter` | `compile_torch_model` | post-training quantisation on a calibrated inputset |
| `BrevitasQATClassifier` / `BrevitasQATRegressor` | `compile_brevitas_qat_model` | the Brevitas layers, chosen during training |
| `ONNXFHEAdapter` | `compile_onnx_model` | post-training quantisation of the ONNX graph |

```python
from hesurrogate.adapters import BrevitasQATClassifier

model = BrevitasQATClassifier(input_dim=4, hidden_dim=8, n_classes=2, n_bits=4)
model.fit(X, y)
pipeline = SplitFHEPipeline([("scaler", StandardScaler()), ("estimator", model)]).fit(X, y)
pipeline.compile(X, rounding_threshold_bits=4)
```

The `compile_*` helpers accept `rounding_threshold_bits` — accumulator rounding that lets
deep networks and tree ensembles compile at all. It does **not** exist on
`concrete.ml.sklearn`'s `compile()`, so adapter-backed pipelines are the only ones where
the FHE search space may widen that knob:

```python
from hesurrogate.core.search_space import FHEParameterSpace

FHEParameterSpace().rounding_bits            # (None,)
FHEParameterSpace.for_adapters().rounding_bits  # (None, 4, 6)
```

### Model-specific notes

- `compile_brevitas_qat_model` has **no** `import_qat` parameter on concrete-ml 1.9; the
  adapter never passes it.
- `compile_onnx_model` requires **opset 14**; the adapter raises with the fix if the model
  uses another opset.
- `torch.onnx.export` without `dynamic_axes` pins batch size to 1; the ONNX plaintext path
  feeds the session in chunks of the declared batch size.
- Classification vs regression: the QAT subclasses are explicit. The generic adapters take
  `task="auto" | "classifier" | "regressor"`; `auto` guesses from the target dtype
  (integer labels with more than one class ⇒ classifier) and is documented as a heuristic.

The adapters' `fit` never retrains a model you handed over — it records the feature width
and puts the module in `eval()` mode.

## Reference measurements

On the development host (CPython 3.11.15, concrete-ml 1.9.0; 4 features, 80 rows,
`StandardScaler` → circuit):

| Adapter | Compile | Max int. bit width | PBS | Clear → simulated accuracy |
| :--- | ---: | ---: | ---: | :--- |
| `TorchPTQAdapter` (MLP 4→8→2, `n_bits=6`) | 0.68 s | 12–13 | 8 | 0.60 → 0.61 |
| `BrevitasQATClassifier` (4→8→2, `n_bits=4`, rounding 4/approximate) | 0.15 s | 8 | 8 | 0.975 → 0.975 |
| `ONNXFHEAdapter` (same MLP, opset 14, `n_bits=6`) | 0.67 s | 12 | 8 | agrees with plaintext on ≥ 90 % of rows |
| `BrevitasQATRegressor` (3 features, y ≈ 2x₀ − x₁) | 0.2 s | >0 | >0 | float R² 0.9726, simulated R² 0.9726 |

Encrypted inference for a PBS-bearing MLP (4→8→2, `n_bits` quantisation) costs far more than
the compile step because keygen allocates keyset tables whose dimension scales roughly tenfold
per bit. Measured on the dev host (`predict_fhe`, N=2 rows):

| n_bits | peak RSS | keygen time |
| :---: | ---: | ---: |
| 2 | 0.79 GB | 0.8 s |
| 3 | 2.11 GB | 3.2 s |
| 4 | 21.5 GB | ~48 s |

The Tier-2 test therefore runs the MLP at `n_bits=3`; `n_bits=4` needs a machine with > 20 GB
free and is not run in CI (7 GB hosted runners). Tree/linear circuits are unaffected — their
evaluation keys stay in the tens of MB at any bit width.

## Limitations

- No marketing/training loop for PTQ or ONNX adapters: those models arrive trained.
- No Keras/TensorFlow importer; convert to ONNX first.
- Compile timings are development-host measurements, not serving latency.
