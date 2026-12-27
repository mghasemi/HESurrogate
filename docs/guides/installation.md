# Installation and environment

HESurrogate compiles and executes models against the Concrete ML binary stack. That stack
is version-locked and architecture-specific, so the environment must be created exactly as
described here before anything else will work.

## Requirements

| Item | Requirement |
| :--- | :--- |
| Python | **CPython 3.11** (3.11.15 is the reference; `concrete-ml` 1.9 declares `>=3.8.1,<3.13`) |
| Platform | **Linux `x86_64`** (`concrete-python` ships `manylinux_2_28` wheels only) |
| System linker | `binutils` (`ld`) — required because `compile()` shells out to `ld --shared` |
| Disk | ~2.2 GB for the virtual environment (with the CPU-only torch wheel) |

The system Python on a typical modern machine (3.12/3.13/3.14) is too new for
`concrete-ml` 1.9. Use a dedicated Python 3.11 interpreter.

## Install from PyPI

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python hesurrogate==0.1.0
```

Optional extras: `hesurrogate[extras]` (sensitivity analysis, plots, encoders),
`hesurrogate[api]` (FastAPI control plane), `hesurrogate[mcp]`, `hesurrogate[mlflow]`,
`hesurrogate[openfhe]` (threshold CKKS/BFV backend: DKG, encrypted vector aggregation
and collective decryption; linux x86_64 manylinux_2_34 wheel).
The wheel ships the `hesurrogate` library and `hesurrogate_mcp`; the `api/` control plane and
`webui/` SPA are repository host applications, not packaged in the wheel.

## Create the environment

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e . --no-deps
```

If your shell already exports a `PYTHONPATH` (for example from another tool's
environment), it will shadow the project venv. Run project code as:

```bash
env -u PYTHONPATH ./.venv/bin/python -c "import hesurrogate; print(hesurrogate.__version__)"
```

### Lean CPU-only torch

`requirements-dev.txt` requires a CPU torch build. The default `torch==2.3.1` wheel from
PyPI is the CUDA build and drags in ~2.8 GB of `nvidia-*` packages that FHE execution never
touches. To install the CPU wheel explicitly:

```bash
uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cpu \
    --reinstall-package torch torch==2.3.1
```

This cuts the environment from ~6.2 GB to ~2.2 GB without changing behaviour.

## Dependency tiers

| File | Contents | Who needs it |
| :--- | :--- | :--- |
| `requirements-core.txt` | `concrete-ml==1.9.0`, `concrete-python==2.10.0`, `numpy==1.26.4`, `pandas==2.0.3`, `scikit-learn==1.5.0`, `scipy`, `joblib`, `cloudpickle`, `requests`, `SKSurrogate` | library installs (`pip install hesurrogate`) |
| `requirements-extras.txt` | SALib, eli5, matplotlib, category-encoders, tqdm, openfhe | explainability, sensitivity, plots, OpenFHE threshold backend |
| `requirements-api.txt` | FastAPI, uvicorn, python-multipart | control plane (`api/`), Web UI |
| `requirements-dev.txt` | all of the above + pytest, xdist, httpx, pygments, ruff | contributors, CI, Docker |
| `requirements-docs.txt` | Sphinx + MyST + autodoc import surface (no FHE binary) | building this documentation |
| `requirements.lock.txt` | verified transitive freeze | exact reproduction |

Do **not** hand-edit the pinned versions. `concrete-python` 2.10.0 is compiled against the
pinned numpy/BLAS surface and pins numpy 1.26.4, scikit-learn 1.5.0, pandas 2.0.3,
xgboost 1.6.2, torch 2.3.1 and onnx 1.17.0. After any dependency change, regenerate
`requirements.lock.txt` and commit it together with the change.

## Docker

`docker/Dockerfile` provides two targets:

| Target | Purpose |
| :--- | :--- |
| `runtime` | the library with the FHE stack, runs the compiled artifacts |
| `dev` | `runtime` plus the test/dev tooling |

Both images install `binutils` explicitly. Without it, compilation fails with:

```text
RuntimeError: Can't emit artifacts: ... sh: 1: ld: not found
```

Build and run the full stack with the compose file:

```bash
docker compose -f docker/docker-compose.yml up hesurrogate-api
```

Or use the published `linux/amd64` image (Docker Hub `mghasemi/hesurrogate`, state in the
`hesurrogate-data` volume, control plane + serving plane + Web UI on :8013):

```bash
docker run -d --name hesurrogate -p 8013:8013 -v hesurrogate-data:/data mghasemi/hesurrogate:latest
curl -fsS http://localhost:8013/api/ready

# compose from the repository root; pulls the published image (builds if absent)
docker compose --profile prod up -d
```

On macOS Apple Silicon the image runs under Rosetta/QEMU emulation (`--platform
linux/amd64`, Docker Desktop's Rosetta setting); native arm64 is blocked upstream, and
compilation/encrypted inference is much slower under translation. Details and tags:
`docker/README.md`.

## Platform and architecture

`concrete-python` publishes `manylinux_2_28` **x86_64** wheels only on Linux (macOS also has
arm64 wheels; Linux arm64 does not). A compiled `server.zip` is therefore specific to
`linux/amd64`. HESurrogate records `os`/`arch`/`device` in every bundle manifest and refuses
to promote a model across architectures rather than warning about it.

On a machine where `import hesurrogate` is only needed for manifests or the registry, no
compiled-concrete wheel is required: the FHE backend is imported lazily.

## Troubleshooting

| Symptom | Cause and fix |
| :--- | :--- |
| Import errors mentioning `pydantic_core` or `ArgsKwargs` | a leaked `PYTHONPATH` is shadowing the venv — prefix commands with `env -u PYTHONPATH` |
| `sh: 1: ld: not found` during `compile()` | install `binutils` |
| A `.artifacts/` directory appears after a failed compile | Concrete's debug dump (MLIR graphs, chosen parameters, traceback). It is git-ignored; keep it for debugging, delete before committing |
| `AttributeError: '_thread._local' object has no attribute 'stack'` | compilation was attempted outside a process's main thread; use `hesurrogate.control.worker.run_in_subprocess` (see {doc}`serving`) |

## Testing tiers

The suite is split into two pytest markers:

| Tier | Command | Scope |
| :--- | :--- | :--- |
| 1 — fast (every PR) | `pytest -m "not fhe_compile and not fhe_execute"` | plaintext fit, millisecond compiles, `fhe="simulate"`, manifest serialization |
| 2 — nightly | `pytest -m "fhe_compile or fhe_execute"` | expensive compiles, keygen, `fhe="execute"` |

Tier 1 legitimately compiles small circuits, because `fhe="simulate"` replays a compiled
circuit on concrete-ml 1.9.
