# Documentation guide

This repository documents **as it progresses**: every phase lands with its design note and
its API pages, because the alternative — a docs sprint at the end — is how the measured
numbers get lost.

## Build

```bash
env -u PYTHONPATH ./.venv/bin/python -m pip install -r requirements-docs.txt
env -u PYTHONPATH ./.venv/bin/python -m sphinx -b html -W --keep-going docs docs/_build/html
# open docs/_build/html/index.html
```

`-W` is not optional in CI: warnings are errors there. A page missing from a toctree, a
duplicate object description, or a docstring that stopped parsing fails the build.

## Where a page belongs

| You are writing | Put it in | Template |
| :--- | :--- | :--- |
| how the library is put together, and the rules every module obeys | `docs/architecture.md` (one page, keep it stable) | prose + tables |
| what a phase decided and what it measured | `docs/phase<N>-design.md` | see below |
| what the control-plane API decided, and what it measured | `docs/api-design.md` (the `api/` host app has no autosummary pages) | same skeleton |
| a user-facing how-to (fit → compile → bundle) | `docs/guides/<topic>.md` | runnable code |
| reference | the docstring itself — `docs/api/index.md` picks it up | Google style |

`api/` is a host application, not a package: it has **no** autosummary page. Its contract is
the OpenAPI document it serves (`/docs`, `/openapi.json`) and its decisions are
`docs/api-design.md`. Two rules keep those honest:

* adding or renaming a router means updating the grouped route table in `docs/deployment.md`
  (the grouped table, not a copy of the 81 paths) and the endpoint map in
  `docs/migration-from-sksurrogate.md` when the route has a SKSurrogate counterpart;
* a new mechanism (a job kind, a gate, a key rule, a refusal) needs a paragraph in
  `api-design.md` under *Decisions* plus, if it is measurable, a row in its measured table —
  never a claim without the number.

Design-note skeleton, in this order (every landed phase has one):

1. **why the stage exists** — the failure it prevents, not a summary of the plan;
2. **decisions** — the shape chosen and the shape rejected, with the reason;
3. a **measured** table — numbers from a run you did, never from the plan's prose;
4. **deliberate non-goals** — what the code refuses to do;
5. **honest gaps** — what the artifact does not prove.

## Docstring rules

* Google style (`Args:` / `Returns:` / `Raises:` / `Attributes:`); napoleon converts it.
* State the claim: which side of the FHE boundary the code runs on, and which `fhe=`
  mode produced a number (`clear` / `simulate` / `execute`).
* No timing or PBS-count claims in docstrings — those go in the design note with the
  measurement attached. A docstring that says "fast" is untested prose.
* Type hints on public APIs; `sphinx-autodoc-typehints` renders them.
* A missing optional package must raise an error naming the extra that provides it.

## Mathematics

MyST renders ``$...$`` inline and ``$$...$$`` display math (the ``dollarmath`` extension is
enabled). Reference pages produced by autodoc use reStructuredText math in docstrings.

## Read the Docs

`.readthedocs.yaml` builds `docs/conf.py` with `fail_on_warning: true` and installs only
`requirements-docs.txt`. That file carries the Sphinx stack plus the packages `autodoc`
needs to import `hesurrogate` (numpy, scipy, scikit-learn, pandas, joblib, cloudpickle,
SKSurrogate) — **not** `concrete-ml`/`torch`. `docs/conf.py` mocks whichever lazy backend
is absent, so the reference renders on a bare builder while local builds still document the
real types.

## Checks before committing docs

```bash
env -u PYTHONPATH ./.venv/bin/python -m sphinx -b html -W --keep-going docs docs/_build/html
env -u PYTHONPATH ./.venv/bin/ruff check .
```

Codes in this guide are snippets, not doctests: the repository does not execute
documentation examples in CI, because most of them compile circuits. If you paste code into
a page, run it once yourself first.
