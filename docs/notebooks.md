# Example notebooks

Three worked examples under `notebooks/`, each runnable offline in about a minute and each
executed headlessly before it is committed. They are deliberately narrow: one protocol step
per notebook, with the numbers printed from the computed frame rather than typed into the
prose.

| Notebook | What it walks through | What it proves |
| :--- | :--- | :--- |
| `01_fhe_tabular_classification.ipynb` | EDA → surrogate search over the FHE space → compilation → the three claims (clear / simulate / execute) → release gate → bundle → client/server encrypted round trip | the whole path, on breast-cancer data, with one encrypted execution compared to simulation |
| `02_brevitas_qat_surrogate.ipynb` | six quantisation-aware MLPs across `n_bits ∈ {2, 4, 8}` and two hidden widths, then the winner compiled with approximate accumulator rounding | accuracy per programmable bootstrap, and the measured wobble of a rounded circuit across recompiles |
| `03_fhe_explainability_and_fidelity.ipynb` | permutation importance, ALE, PDP, fidelity (label agreement / probability shift / ECE drift), circuit counters, one report | the diagnostics describe the **compiled circuit**, not the float model |

## Running them

```bash
env -u PYTHONPATH ./.venv/bin/python -m jupyter nbconvert --to notebook --execute \
    --stdout notebooks/01_fhe_tabular_classification.ipynb > /dev/null
```

or open them in JupyterLab with the project venv as the kernel. They need the development
requirements (`nbformat`, `nbclient`, `ipykernel`) plus the FHE stack; nothing else.

## What is committed and what is not

* **The `.ipynb` files ship without stored outputs**, and this page says "verified
  headlessly" rather than "here is the executed notebook". Execution is the acceptance gate:
  a notebook that "looks right" is not evidence.
* Everything a notebook writes (bundles, keys, reports, figures) goes to a temporary
  directory created in its first cell. `notebooks/` holds three `.ipynb` files and this
  README — no artifacts, no checkpoints.
* Notebook cells are excluded from `ruff check .` (see `pyproject.toml`): they are
  prose-first, and driving them to the 100-column limit would wrap the f-strings that print
  the measured tables. Library code stays lint-clean.

## The traps they document

Each notebook names the failure modes it walked into, because they are not obvious:

1. **Search checkpoints resume.** `max_evals` is a total budget and SKSurrogate persists
   progress to `<task_name>.pkl`; without an explicit `checkpoint_dir` a second run of the
   same task returns in 0.00 s with an unfitted placeholder. Notebook 01 passes a scratch
   directory for exactly this reason.
2. **An approximately-rounded circuit is not reproducible across compiles.** One fitted
   model compiled three times gave three different simulated accuracies; the `clear` graph
   was identical every time. Notebook 02 measures the spread instead of hiding it.
3. **`predict_float` and `predict_clear` coincide for a Brevitas module** — quantisers are in
   the forward pass, so there is no unquantised twin. Notebook 02 asserts that rather than
   printing two identical rows and calling it a comparison.
4. **Not every adapter can be bundled yet.** The QAT module and its `QuantizedModule` are not
   `cloudpickle`-able on this pin; notebook 02 prints the three offending members instead of
   shipping a bundle whose reload would change behaviour.
