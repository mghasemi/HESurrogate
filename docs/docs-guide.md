# Documentation guide

The published site is written for **users of HESurrogate**: how to install it, build and
search a model, compile and verify it, package and serve it, and what the current limits
are. Design rationale and progress tracking are not part of the published pages.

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
| a user-facing how-to (install, search, compile, bundle, serve, explain) | `docs/guides/<topic>.md` | runnable code + reference tables |
| what the control-plane API does, and what it measured | `docs/api-design.md` (the `api/` host app has no autosummary pages) | same skeleton |
| reference | the docstring itself — `docs/api/index.md` picks it up | Google style |

`api/` is a host application, not a package: it has **no** autosummary page. Its contract is
the OpenAPI document it serves (`/docs`, `/openapi.json`) and its notes live in
`docs/api-design.md`. Two rules keep those honest:

* adding or renaming a router means updating the grouped route table in `docs/deployment.md`
  (the grouped table, not a copy of the 81 paths) and the endpoint map in
  `docs/migration-from-sksurrogate.md` when the route has a SKSurrogate counterpart;
* a new mechanism (a job kind, a gate, a key rule, a refusal) needs a paragraph in
  `api-design.md` under *Decisions* plus, if it is measurable, a row in its measured table —
  never a claim without the number.

User-guide skeleton, in this order:

1. **what it does** — the task the page helps the reader complete;
2. **usage** — runnable snippets with the actual API names;
3. **reference tables** — parameters, layouts, measured numbers from a run you did;
4. **limitations** — what the code refuses to do or does not prove yet.

Development plans and task trackers stay out of the published pages.

## Docstring rules

* Google style (`Args:` / `Returns:` / `Raises:` / `Attributes:`); napoleon converts it.
* State the claim: which side of the FHE boundary the code runs on, and which `fhe=`
  mode produced a number (`clear` / `simulate` / `execute`).
* No timing or PBS-count claims in docstrings — those go in a guide table with the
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
