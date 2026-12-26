# Example notebooks and benchmarks

## Example notebooks

Three executed notebooks live in `notebooks/`, each runnable offline in about a minute and
verified headlessly with `nbclient` (`allow_errors=False`, 0 errors) before commit:

| Notebook | Walks through |
| :--- | :--- |
| `01_fhe_tabular_classification.ipynb` | search → compile → three claims → gate → bundle → encrypted round trip |
| `02_brevitas_qat_surrogate.ipynb` | quantisation-aware MLP sweep and an approximately-rounded compile |
| `03_fhe_explainability_and_fidelity.ipynb` | importance, ALE, PDP, fidelity, circuit counters, report |

They are shipped **without** stored outputs: execution is the gate, not a snapshot. To run
them:

```bash
env -u PYTHONPATH ./.venv/bin/jupyter lab
```

`notebooks/README.md` and {doc}`../notebooks` describe what "verified" means for each.

## Benchmark suite

`benchmarks/p8_suite.py` produces `p8_suite.json` and `p8_suite.md` (Markdown rendered from
the JSON). It covers:

- accuracy (float / clear / simulate), compile time, keygen time, evaluation-key and
  ciphertext sizes, and per-row encrypt/evaluate/decrypt latency;
- linear, tree, XGBoost and QAT models on breast-cancer, wine and iris;
- failed configurations recorded as failed rows with the error instead of being dropped.

Regenerate the snapshot from the repository root:

```bash
env -u PYTHONPATH ./.venv/bin/python benchmarks/p8_suite.py
```

Other snapshots in `benchmarks/` cover the API flow, explainability, federation and the
hybrid runtime, each with a generator script.

## Honest FHE Benchmark (pre-registered protocol)

[`benchmarks/DESIGN.md`](https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/DESIGN.md)
is the frozen pre-registered protocol (v1.0.0) for the Honest FHE Benchmark: eight offline
tabular datasets (4 classification, 4 regression), two equal-budget arms — Baseline (plaintext
AutoML then post-hoc quantisation/compilation) and HESurrogate (simulation-scored
`FHESurrogateSearch` with circuit-profile budgets) — sealed held-out splits, simulation vs
encrypted-execution divergence, Pareto-frontier definitions and a descriptive statistical
plan. The machine-readable source of truth is `benchmarks/honest_benchmark.py`; reproduce or
validate the frozen protocol from the repository root:

```bash
env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --protocol --compact
env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --check
```

The `protocol_sha256`, dataset fingerprints and split fingerprints are pinned in
`tests/test_honest_benchmark_protocol.py`; edits to the protocol are append-only in the
`Deviations` log of `DESIGN.md`. Measured results on the frozen protocol are published in
{doc}`honest-benchmark` (paired endpoint, finalist costs, Pareto frontier counts,
simulation-vs-execution divergence and negative results); the archive is citable at Zenodo
DOI [`10.5281/zenodo.25669296`](https://doi.org/10.5281/zenodo.25669296).

## What to watch for

**Compile-time nondeterminism affects `fhe="simulate"` too.** One fitted,
approximately-rounded QAT model compiled three times gave simulated accuracies
0.789 / 0.840 / 0.834 (labels matching `clear`: 156 / 159 / 162). A one-point CV gap is
therefore not a ranking; the release gate compares decisions plus a tolerance over at least
two keygens.

**The search resumes from a checkpoint file.** A run without `checkpoint_dir` resumes
`<task_name>.pkl` from the current working directory, so it can return in 0.00 s with an
unfitted placeholder. Always pass an explicit `checkpoint_dir` when you want a fresh run.

## Documentation build

The Sphinx + MyST site lives in `docs/`; warnings are fatal:

```bash
env -u PYTHONPATH ./.venv/bin/python -m pip install -r requirements-docs.txt
env -u PYTHONPATH ./.venv/bin/python -m sphinx -b html -W --keep-going docs docs/_build/html
```

The published site is at <https://hesurrogate.readthedocs.io/en/latest/>.

- The per-module API reference is generated from `docs/api/index.md` (autosummary pages);
  do not hand-write API pages — add one line there when adding a public module.
- Docstrings are Google style and carry no timing or PBS-count claims (those belong in a
  benchmark or guide table with the measurement attached).
- `import hesurrogate` must stay free of `concrete` and `torch`; `docs/conf.py` mocks the
  missing lazy backend so the reference builds without a compiled-concrete wheel.

## Limitations

- `HEModelBundle` cannot persist the Brevitas adapter: `quantized_module_` holds ctypes and
  the trained module trips Brevitas 0.10.2's `UpdateStateDictImpl` enum. Notebook 02
  prints the three members; a state-dict-based persistence path is not implemented yet
  (the recompilation hook covers scikit-learn estimators only).
- No stored notebook outputs in git.
- No benchmark numbers in docstrings that were not measured on the development host.
