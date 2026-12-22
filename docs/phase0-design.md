# Phase 0 — repository, pinned environment and dual-tier CI

**Why this stage exists.** Everything else in the project compiles and executes against a
binary FHE stack whose wheel is x86_64-only and whose `concrete-python` version must match the
`concrete-ml` release. Without an exact environment, a CI tier split and the boundary
invariants encoded from day one, a "compiles here" result means nothing.

## Decisions

- **CPython 3.11.15** in a uv-managed `./.venv/` (git-ignored).
  `concrete-ml` 1.9.0 declares `requires_python >=3.8.1,<3.13`; the host's system Python 3.14
  cannot be used, and every command runs as
  `env -u PYTHONPATH ./.venv/bin/python …` to defeat the leaked `PYTHONPATH`.
- **Pinned stack, never loosened by hand:** `concrete-ml==1.9.0` pins
  `concrete-python==2.10.0`, `numpy==1.26.4`, `scikit-learn==1.5.0`, `pandas==2.0.3`,
  `xgboost==1.6.2`, `torch==2.3.1`, `onnx==1.17.0`; the `concrete-python` wheel is compiled
  against that numpy/BLAS surface.
- **Lean CPU-only torch.** The default `torch==2.3.1` wheel drags in ~2.8 GB of CUDA packages
  PBS execution never touches; installing the CPU wheel cuts the venv from ~6.2 GB to **2.2 GB**.
- **Tiered requirements:** `requirements-core.txt`, `requirements-extras.txt`,
  `requirements-api.txt`, `requirements-dev.txt`, `requirements-docs.txt` and the verified
  transitive freeze `requirements.lock.txt` (regenerated and committed with any dependency
  change).
- **Dual-tier testing from the start:** pytest markers `fhe_compile` / `fhe_execute`;
  `.github/workflows/ci.yml` runs Tier 1 (`pytest -m "not fhe_compile and not fhe_execute"`,
  ruff, import-contract guard) on every PR; `fhe-nightly.yml` runs Tier 2 on cron and manual
  dispatch. Tier 1 may compile millisecond circuits because `fhe="simulate"` replays a
  compiled circuit on concrete-ml 1.9 — "no compilation in Tier 1" is not an option, so
  anything slow is gated by marker.
- **Docker images (`runtime` + `dev` targets)** install `binutils` explicitly: `compile()`
  shells out to `ld --shared`, without it concrete fails with
  `RuntimeError: Can't emit artifacts: ... sh: 1: ld: not found`.
- **Architecture is first-class metadata.** `concrete-python` publishes `manylinux_2_28`
  x86_64 wheels only on Linux (macOS also gets arm64; Linux arm64 does not), so compiled
  `server.zip` artifacts are `linux/amd64`. Manifests record `os`/`arch`, and the Phase 4
  registry blocks cross-architecture promotion rather than warning.
- **Catalogue and documentation mechanics start with the repo:** `ruff check .` (line length
  100) and `import hesurrogate` must not import `concrete`, `concrete.ml` or `torch` (enforced
  in CI so manifests/registry tooling work without a compiled-concrete wheel).

## Measured on this host

| Item | Value |
| :--- | ---: |
| Reference interpreter | CPython 3.11.15 |
| `concrete-ml` / `concrete-python` | 1.9.0 / 2.10.0 |
| `.venv` size (CPU-only torch) | 2.2 GB |
| `SplitFHEPipeline.compile` on a 4-feature logistic regression | 0.05 s |
| Wheel platform | `manylinux_2_28_x86_64` (`linux/amd64`) |
| Tier-1 / Tier-2 tests today (2026-12-22) | 383 / 12 |

Verified API facts that changed the plan's wording (full table in `README.md`):
`fhe="simulate"` requires a compiled circuit; `max_bit_width` is the method
`circuit.graph.maximum_integer_bit_width()`; `concrete.__version__` does not exist;
`use_virtual_lib` is gone from the 1.x `Configuration`; `n_bits` is rejected by quantised
neural networks (they take `module__n_w_bits` / `module__n_a_bits` / `module__n_accum_bits`);
`rounding_threshold_bits` is not accepted by `concrete.ml.sklearn` estimators; and
`KNeighborsClassifier` does not compile (`RuntimeError: NoParametersFound` at `n_bits` 4/6,
"function cannot be compiled" at 8).

## Deliberate non-goals

- No `linux/arm64` Docker target: blocked upstream (no aarch64 wheel, no multi-arch Zama
  image). Tracked as P0.4; re-test when the entry condition is met.
- No GPU build: the CPU torch wheel is equivalent for Concrete ML and a third of the size.
- No loosened dependency pins: the concrete wheel is compiled against the numpy/BLAS surface.

## Honest gaps

- **P0.4 remains upstream-blocked** (re-verified 2026-12-21/22: `concrete-python` 2.11.0 is
  still x86_64-only on Linux; `zamafhe/concrete-ml` has no arm64 tag; `concrete-ml` latest
  1.9.0 still pins `concrete-python==2.10.0`).
- A failed compilation dumps `.artifacts/` (MLIR graphs, chosen parameters, traceback) into the
  current directory — concrete-python's DebugArtifacts. It is git-ignored; keep it when
  diagnosing, delete it before committing.
