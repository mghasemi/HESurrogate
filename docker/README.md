# Docker images

Two targets from one `docker/Dockerfile` (build context = repository root):

| Target | Purpose | Contains |
| :--- | :--- | :--- |
| `runtime` (default) | compile + serve FHE models | pinned stack, non-root user, **no** test tooling, `binutils` |
| `dev` | CI and local iteration | the above + pytest/xdist/ruff + the test suite |

```bash
# runtime image (also runs a build-time compile smoke check)
docker build -f docker/Dockerfile --target runtime -t hesurrogate:dev .

# dev/test image, then the Tier-1 suite inside it
docker build -f docker/Dockerfile --target dev -t hesurrogate:dev-tools .
docker run --rm -e OMP_NUM_THREADS=4 hesurrogate:dev-tools

# or via compose
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm hesurrogate-dev
```

## Platform support (measured 2026-12-21, not assumed)

| Platform | Status | Evidence |
| :--- | :--- | :--- |
| `linux/amd64` | **supported** | builds here; Tier-1 + Tier-2 suites pass inside the image |
| `linux/arm64` | **blocked upstream** | `concrete-python` 2.10.0 publishes `manylinux_2_28_x86_64` wheels only for Linux (macOS also gets arm64 wheels — Linux does not). The `zamafhe/concrete-ml` image is `amd64`-only on **all 35 tags** (Docker Hub API), so there is no arm64 base to inherit either. |

**Entry condition for arm64:** an upstream `concrete-python` Linux aarch64 wheel, or a multi-arch
Zama image. Until then a `linux/arm64` build would fail at `pip install`, which is why
`.github/workflows/docker.yml` has no arm64 job — a workflow that always fails is worse than a
documented blocker.

## Why the plan's `FROM zamafhe/concrete-ml` is not used

The implementation plan (§2 Phase 0.2) proposed basing both images on the Zama image. Three measured
reasons not to:

1. **Version skew.** The newest `zamafhe/concrete-ml` tag is `v1.8.0` (pushed 2025-01-08); this
   project pins `concrete-ml==1.9.0` / `concrete-python==2.10.0`. A manifest that records
   `concrete-ml 1.9.0` but runs 1.8.0 is a provenance lie.
2. **No arm64.** Every tag is `amd64` — the plan's premise of a multi-arch base does not hold.
3. **CUDA torch.** The image ships a CUDA build of torch; PBS execution is CPU-only, so ~2.8 GB of
   `nvidia-*` wheels are dead weight in a serving image.

Building from `requirements-core.txt`/`requirements-extras.txt`/`requirements-api.txt` with
`--extra-index-url https://download.pytorch.org/whl/cpu` keeps the image on exactly the stack the
local venv was verified against, at a fraction of the size.

## Hard runtime requirements baked into the image

- **`binutils` (the system linker).** `model.compile()` shells out to `ld` to link the generated
  MLIR object files into the circuit's shared library. On a `-slim` base without binutils it fails
  with `RuntimeError: Can't emit artifacts: ... sh: 1: ld: not found` (observed during this image's
  first build). Any deployment that *compiles* — not just serves — needs it.
- **glibc ≥ 2.28** (the wheel is `manylinux_2_28`). Debian bookworm = 2.36 ✓; Alpine/musl ✗.
- **`OMP_NUM_THREADS`** set explicitly (default `1`). PBS is CPU-bound; left unset, OpenMP/BLAS
  oversubscribe the container's vCPUs and encrypted inference slows down under load. Phase 6.2 tunes
  this against worker count.

## Notes

- The image runs as uid `10001` (`hesurrogate`), and `PYTHONPATH` is cleared so a stray mount cannot
  shadow the venv — the same failure mode that bites interactive shells on the dev host.
- Compiled circuits are **architecture-specific**; a `server.zip` produced in this `amd64` image
  cannot be executed on arm64 (see the registry rules in the plan §2 Phase 4.4).
- Sizes measured after the first successful build: `runtime` **3.67 GB on disk** (957 MB compressed),
  `dev` **3.73 GB** (971 MB) — dominated by `concrete` and CPU torch.
- `docker run … bash -l` drops `/opt/venv/bin` from `PATH` (a login shell re-reads the profile), so
  `python` then resolves to the base image's interpreter and `import concrete` fails. Use the default
  entrypoint, `--entrypoint python`, or a non-login `sh -c` when probing the image.
