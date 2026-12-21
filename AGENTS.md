# AGENTS.md — HESurrogate

Agent and contributor contract for this repository. Read this before touching code.

## What this project is

HESurrogate is the **FHE-compatible analogue of SKSurrogate** (`../sksurrogate/`, the sibling
checkout that is the behavioural reference). It reuses SKSurrogate's optimization core — surrogate
hyperparameter search, `EOA`/`AML` pipeline evolution, schema-v2 manifests, model bundles, post-hoc
diagnostics — and re-targets it at models compilable by **Concrete ML** for Fully Homomorphic
Encryption.

Canonical spec: **`hesurrogate_implementation_plan.md`** (repository root, **git-ignored** — read it
from disk; it will not exist in a fresh clone). Progress is tracked in the Vikunja project
**HESurrogate — FHE-compatible SKSurrogate** (one parent task per phase P0–P8, one subtask per
numbered plan item).

## Local-only reference material (git-ignored, present in this checkout)

| Path | Use |
| :--- | :--- |
| `hesurrogate_implementation_plan.md` | the phased spec; every task maps to a numbered item here |
| `ConcreteDocs/ConcreteML0{0..8}.md` | Concrete ML manual, ~12k–30k lines per volume — search it before guessing an API |
| `ConcreteDocs/ConcreteML.pdf`, `Concrete.pdf` | compiled manuals (same content, better for figures) |
| `ConcreteDocs/TFHE-rs.pdf` | TFHE-rs ciphertext interoperability (Phase 7) |
| `ConcreteDocs/XGBoost.pdf` | XGBoost internals — relevant to `XGBClassifier`/`XGBRegressor` FHE conversion |
| `ConcreteDocs/Zama Protocol.pdf` | protocol-level background (keys, ciphertext formats) |

Both entries are in `.gitignore` by the owner's explicit choice. Never "helpfully" add them back.

## Non-negotiable design invariants

1. **Plaintext search, simulated evaluation.** Optimization, cross-validation, acquisition and
   scoring run in plaintext; candidate models are evaluated with `fhe="simulate"` (Virtual Library)
   so quantization loss and PBS noise are visible at plaintext speed.
2. **Strict client/server split.** `client_preprocessor` = `pipeline[:-1]` (arbitrary scikit-learn,
   plaintext, client side). `fhe_estimator` = `pipeline[-1]` (must implement Concrete ML's
   quantization/compilation interface). Nothing else crosses the FHE boundary. The server must never
   receive plaintext features.
3. **Never conflate simulation with encrypted execution.** A `fhe="simulate"` number, a clean
   `model.compile()` return, and a cryptographically executed result are three different claims.
   Report which one a number came from, every time. A compiled circuit that reproduces simulated
   predictions on `N=3` rows is evidence, not a proof of cryptographic correctness.
4. **Nothing runs on the server that cannot run in an FHE circuit.** Excluded by design: server-side
   live drift monitoring, encrypted general retraining, heterogeneous stacking ensembles, recursive
   encrypted forecasting. Monitoring/auditing belongs to optional **client-side** SDK hooks.

## Environment

- Interpreter: **CPython 3.11.15**, venv at `./.venv/` (git-ignored).
  `concrete-ml` 1.9.0 requires `>=3.8.1,<3.13`; the system Python 3.14 **cannot** be used.
- **Always** run code as `env -u PYTHONPATH ./.venv/bin/python …`. The interactive shell leaks a
  `PYTHONPATH` into Hermes' own Python 3.14 environment, which shadows the project venv and breaks
  imports in confusing ways.
- Install/rebuild: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r
  requirements-dev.txt && uv pip install --python .venv/bin/python -e . --no-deps`.
- `requirements.lock.txt` is the verified transitive freeze. Regenerate it after any dependency
  change and commit the diff with the change.
- `concrete-ml` pins `concrete-python==2.10.0`, `numpy==1.26.4`, `scikit-learn==1.5.0`,
  `pandas==2.0.3`, `xgboost==1.6.2`, `torch==2.3.1`, `onnx==1.17.0`. **Do not loosen these** —
  the `concrete-python` wheel is compiled against that numpy/BLAS surface.
- `concrete-python` ships **x86_64 `manylinux_2_28` wheels only on Linux** (macOS additionally gets
  arm64 wheels; Linux arm64 does not). Compiled `server.zip` artifacts
  are therefore `linux/amd64` on this host; arm64 needs the `zamaorg/concrete-ml` Docker image.
  Manifests must record `os`/`arch`, and promotion across architectures must be blocked, not warned.

## Testing discipline

| Tier | Command | Allowed to touch |
| :--- | :--- | :--- |
| 1 — fast (every PR) | `pytest -m "not fhe_compile and not fhe_execute"` | plaintext fit, **small** `compile()`, `fhe="simulate"`, manifest serialization |
| 2 — nightly | `pytest -m "fhe_compile or fhe_execute"` | expensive compile, keygen, `fhe="execute"`, simulation-vs-encrypted bit-exactness |

- `fhe="simulate"` requires a compiled circuit (verified: it replays `fhe_circuit.simulate`). Tier 1
  therefore *does* compile — but only models that compile in milliseconds. Gate anything slower;
  never assert "no compilation in Tier 1", because that is not an option in concrete-ml 1.9.
- Any test that calls `keygen()` or `fhe="execute"` **must** carry the `fhe_execute` marker; anything
  whose compile step takes more than a few seconds carries `fhe_compile`.
- Fast-tier tests must be deterministic: fixed seeds (`np.random.default_rng(seed)`), no wall-clock
  assertions.
- Keep benchmark snapshots (`*_before_fix.json`) whenever a change moves a number.

## Code conventions

- `import hesurrogate` must **not** import `concrete`, `concrete.ml` or `torch`. The FHE backend is
  imported lazily inside functions. A CI step enforces this (see `.github/workflows/ci.yml`); keep it
  passing so manifests/registry tooling works on machines without a compiled-concrete wheel.
- A missing optional package must raise an error naming the extra that provides it, never a bare
  `ImportError` from deep inside a lazily-imported path.
- Public functions carry docstrings that state **which side of the FHE boundary** they execute on
  (client / server / plaintext-search) and which `fhe=` mode they use.
- Type hints on public APIs; `ruff check .` must stay clean (line length 100).

## Git conventions

- Commit per meaningful milestone; never leave a day of work uncommitted.
- Prefixes: `[WIP]`, `[Fix: …]`, `[Test: …]`, `[Chore: …]`, `[Feat: …]`, `[Docs: …]`.
- Never delete code without verifying it is unused; never commit `.venv/`, `ConcreteDocs/`, the plan
  file, compiled artifacts (`*.zip`, `*.hebundle`), keys, or anything under `secrets/`.

## Current status

- **Phase 0 — near complete.** Landed: git repository, pinned CPython 3.11.15 environment
  (`concrete-ml==1.9.0` / `concrete-python==2.10.0`, lean CPU-only torch, 2.2 GB venv), tiered
  `requirements*.txt` + `requirements.lock.txt`, dual-tier CI skeleton, package skeleton, and a
  five-test Tier-1/Tier-2 suite that fits, compiles, simulates **and** executes encrypted (bit-exact
  on the toy problem). Remaining Phase 0 item: multi-arch Dockerfiles (`P0.2`).
- Phases 1–8: not started. Phase 1 (`SplitFHEPipeline` + Concrete ML estimator catalogue) is the
  critical path; everything else depends on the boundary being real code.
- Design facts worth re-reading before Phase 2: `fhe="simulate"` needs a compiled circuit, the
  profiler primitive is `circuit.graph.maximum_integer_bit_width()`, and `concrete.__version__` does
  not exist (see the verified-facts table in `README.md`).
