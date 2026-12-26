# Docker images

Two targets from one `docker/Dockerfile` (build context = repository root):

| Target | Purpose | Contains |
| :--- | :--- | :--- |
| `runtime` (default) | compile + serve FHE models | pinned stack, non-root user, **no** test tooling, `binutils`, compiled React SPA at `/app/webui/dist` |
| `dev` | CI and local iteration | the above stack + pytest/xdist/ruff + the test suite (no SPA) |

A third build stage (`webui`, `node:22-bookworm-slim`) runs `npm ci && npm run build` and the
runtime target copies its `dist/` — Node is not present in the runtime image.

```bash
# runtime image (also runs a build-time compile smoke check)
docker build -f docker/Dockerfile --target runtime -t hesurrogate:dev .

# dev/test image, then the Tier-1 suite inside it
docker build -f docker/Dockerfile --target dev -t hesurrogate:dev-tools .
docker run --rm -e OMP_NUM_THREADS=4 hesurrogate:dev-tools

# or via compose profiles (Web UI P8.3)
docker compose -f docker/docker-compose.yml --profile prod up -d      # API + SPA on :8013
docker compose -f docker/docker-compose.yml --profile dev up          # API :8013 + Vite :5174
docker compose -f docker/docker-compose.yml --profile tools build     # runtime + dev images
docker compose -f docker/docker-compose.yml --profile tools run --rm hesurrogate-dev
```

`hesurrogate-api` has no profile, so both `dev` and `prod` include it; `tools` hides the
one-shot smoke and pytest services so `up` never launches the test suite. `webui-dev` mounts
`../webui` into a `node:22-bookworm-slim` container with a named `node_modules` volume,
runs `npm run dev -- --host 0.0.0.0`, and proxies `/api` to `http://hesurrogate-api:8013`.
The compose file also exists as `../docker-compose.yml`, so `docker compose --profile prod
up -d` works from the repository root without `-f`.

## Published image (Docker Hub)

The `runtime` target is published as `mghasemi/hesurrogate` — a single `linux/amd64`
manifest (no arm64, see below).

| Tag | Meaning |
| :--- | :--- |
| `latest` | newest build from `main` / release tags (moves on every `main` push) |
| `0.1.0` | immutable release build (pushed only by the `v0.1.0` tag workflow) |
| `v0.1.0` | git release tag (immutable) |
| `0.1.0.dev0` | pre-release dev build (kept for earlier pins) |

```bash
# one command: control plane + serving plane + Web UI on :8013, state in a named volume
docker run -d --name hesurrogate -p 8013:8013 -v hesurrogate-data:/data \
  mghasemi/hesurrogate:latest
curl -fsS http://localhost:8013/api/ready

# or compose from the repository root: pulls the published image (builds when absent)
docker compose --profile prod up -d
# pin a version:
HESURROGATE_TAG=0.1.0.dev0 docker compose --profile prod up -d
```

`docker compose pull hesurrogate-api` fetches the published image; `up` with both `build`
and `image` set builds the checkout when the image is not present locally. The publish job
in `.github/workflows/docker.yml` moves `latest` on pushes to `main` and publishes git tag
+ version + `latest` on `v*` tags (release version tags are never re-pointed by later
`main` commits), after the in-image Tier-1/Tier-2 smoke tests, using the
`DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` repository secrets.

**Measured 2026-12-26** (v0.1.0 release): `mghasemi/hesurrogate:0.1.0`, `:v0.1.0` and
`:latest` point at manifest
`sha256:18503b4bccf9dde7566f0fdee73ae59c55fbfdf0b74ba6359349a9dfe8e9a8b3` — architecture
`amd64/linux`, 969,778,386 B compressed (3.73 GB on disk); Docker workflow run
`51911072008` (main) and run `51911711479` (tag) both passed `build-and-test` + `publish`.
The pre-release tags `0.1.0.dev0`/`latest` earlier resolved to
`sha256:55458b50e68e7a3ea89104e7d12600d27562c42e928018479fb15cf9df0bffc0` (969,778,053 B;
run `51909114087`). Smoke of the same image content: `hesurrogate 0.1.0` +
`concrete-ml 1.9.0` + `concrete-python 2.10.0`; container uid 10001; `/api/ready` 200
(`status: ready`, `storage_writable: true`, `compiler_linker: true`), `/` 200 (562 B SPA),
`/api/health` 200; compose `--profile prod up -d` reported `healthy`. Note: the pre-fix
workflow also pushed the package version on every `main` push, so `0.1.0` was re-pointed
once to a post-release `main` build (`latest` follows `main`); the workflow now pushes only
`latest` on `main` and version tags only on `v*`. Pin a digest or `vX.Y.Z` for a fixed artifact.

### macOS Apple Silicon (arm64 host, amd64 image)

Native `linux/arm64` remains blocked (below). The published image is `linux/amd64` only and
runs on Apple Silicon through x86-64 emulation:

- **Docker Desktop:** enable *Settings → General → "Use Rosetta for x86_64/amd64 emulation
  on Apple Silicon"* (Rosetta 2 installed). Without it, Docker falls back to QEMU, which is
  much slower on `concrete`'s CPU-bound MLIR/PBS code.
- **CLI:** pass the platform explicitly so a pull cannot resolve a wrong-arch manifest:
  `docker run --platform linux/amd64 -p 8013:8013 -v hesurrogate-data:/data mghasemi/hesurrogate:latest`.
  For compose: `DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose --profile prod up -d`.
- **Colima/Lima:** create the VM with `--vm-type vz --vz-rosetta`, or accept QEMU.
- **Performance caveat:** compilation and encrypted inference are markedly slower under
  translation (PBS is CPU-bound); run benchmarks on an amd64 Linux host. A `server.zip`
  compiled under emulation is still an `amd64` artifact and its manifest records
  `os: linux`, `arch: amd64`.

### Measured Web UI packaging (2026-12-22)

| Check | Result |
| :--- | :--- |
| `--profile prod up` | `/api/ready` 200; `/` 200 (562 B, SPA title `HESurrogate Control Plane`); `/datasets` returns the same SPA index; JS asset 200; uid **10001**; healthcheck **healthy**; image **3.72 GB** |
| `--profile dev up` | Vite **8.4.5** ready in **113 ms** (npm ci: 142 packages in 8 s); `/@vite/client` 200; `/src/main.tsx` transformed 200; `/api/health` through the proxy 200; HMR log `page reload src/main.tsx` after editing a source file |
| Runtime smoke | `docker run --rm mghasemi/hesurrogate:latest` → `hesurrogate 0.1.0.dev0 ready`; `hesurrogate:dev-tools` still builds |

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
  `dev` **3.73 GB** (971 MB) — dominated by `concrete` and CPU torch. After the Web UI stage
  (P8.3) the runtime image is **3.72 GB** (the SPA adds ~1 MB; the Node stage is build-only).
- `docker run … bash -l` drops `/opt/venv/bin` from `PATH` (a login shell re-reads the profile), so
  `python` then resolves to the base image's interpreter and `import concrete` fails. Use the default
  entrypoint, `--entrypoint python`, or a non-login `sh -c` when probing the image.
