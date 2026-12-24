# Phase 8 — example notebooks, benchmark suite and documentation

**Why this stage exists.** Phases 0–7 built and verified the machinery. Phase 8 turns it into
repeatable evidence a reader can run and a documentation site that cannot drift from the code.

## What landed

- **P8.1 — three executed notebooks** in `notebooks/`, each runnable offline in about a minute
  and verified headlessly with `nbclient` (`allow_errors=False`, 0 errors) before commit:
  `01_fhe_tabular_classification.ipynb` (search → compile → three claims → gate → bundle →
  encrypted round trip), `02_brevitas_qat_surrogate.ipynb` (quantisation-aware MLP sweep and
  an approximately-rounded compile), `03_fhe_explainability_and_fidelity.ipynb` (importance,
  ALE, PDP, fidelity, circuit counters, report). They are shipped **without** stored outputs;
  `notebooks/README.md` and `docs/notebooks.md` state what "verified" means.
- **P8.2 — benchmark suite:** `benchmarks/p8_suite.py` generates `p8_suite.json` and
  `p8_suite.md` (the Markdown is rendered from the JSON) covering accuracy (float / clear /
  simulate), compile, keygen, evaluation-key and ciphertext bytes, and per-row
  encrypt/evaluate/decrypt latency across linear, tree, XGBoost and QAT models on
  breast-cancer, wine and iris. Failed configurations are recorded as failed rows with the
  error instead of being dropped.
- **P8.3 — documentation:** the Sphinx + MyST site in `docs/` (per-module autosummary API
  reference, phase design notes, `deployment.md`, `migration-from-sksurrogate.md`), Read the
  Docs configuration with `-W` fatal warnings, and the dual-tier notebook tooling declared in
  `requirements-dev.txt` (`nbformat`, `nbclient`, `ipykernel`).
- **Library fixes the notebooks exposed:** the QAT adapter now seeds torch before constructing
  the module (pinned by two regression tests), and the search resumes `<task_name>.pkl` from
  the CWD, so a run without `checkpoint_dir` could return in 0.00 s with an unfitted
  placeholder (`search.py` docs and `AGENTS.md` record both traps).

## Measured on this host

| Check | Result |
| :--- | :--- |
| Notebooks executed headlessly (`nbclient`, `allow_errors=False`) | 3 of 3, 0 errors |
| Benchmark suite configurations | 12 (linear / tree / XGBoost / QAT × breast-cancer / wine / iris) |
| Sphinx build (`sphinx -b html -W --keep-going docs …`) | succeeds, 0 warnings |
| Vitest component/unit suite (added later by the Web UI plan) | 59 tests / 8 files |

Compile-time nondeterminism measured while validating notebook 02: one fitted,
approximately-rounded QAT model compiled three times gave simulated accuracies **0.789 /
0.840 / 0.834** (labels matching `clear`: 156 / 159 / 162). The nondeterminism therefore hits
`fhe="simulate"` too — a one-point CV gap is not a ranking.

## Deliberate non-goals

- No stored notebook outputs in git (execution is the gate, not a snapshot).
- No benchmark numbers in docstrings or design-note prose that were not measured on this host.
- No doc build skipped on warnings: `-W` / Read the Docs `fail_on_warning: true`.

## Honest gaps

- **The docs site is published on Read the Docs** at
  <https://hesurrogate.readthedocs.io/en/latest/> (project `hesurrogate`); the
  `.readthedocs.yaml` and Sphinx configuration use `fail_on_warning: true`.
- **`HEModelBundle` cannot persist the Brevitas adapter** — `quantized_module_` holds ctypes
  and the trained module trips Brevitas 0.10.2's `UpdateStateDictImpl` enum. Notebook 02
  prints the three members; a state-dict-based persistence path is the follow-up (P4.4's
  recompilation hook covers sklearn only).
- **A one-point CV gap is not a ranking** (see the recompile wobble above): the release gate
  compares decisions plus tolerance over at least two keygens rather than exact arrays.
