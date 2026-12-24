# syntax=docker/dockerfile:1.7
# =============================================================================
# HESurrogate — FHE model compilation / serving image
# =============================================================================
# Platform support (measured 2026-12-21, see docker/README.md for the evidence):
#   linux/amd64  YES — buildable here, CI-verified.
#   linux/arm64  NO  — blocked upstream: concrete-python publishes no Linux
#                     aarch64 wheel, and the Zama base image is amd64-only.
#
# Why the plan's "FROM zamafhe/concrete-ml" is not used:
#   * that image has no arm64 variant at all (35/35 tags amd64),
#   * its newest tag is v1.8.0 (2025-01-08), while this project pins
#     concrete-ml==1.9.0 / concrete-python==2.10.0,
#   * it ships a CUDA torch build; PBS execution is CPU-only.
# Building from our own pins keeps the image and the verified venv on the same
# stack, which is what the manifest provenance (Phase 4) must be able to trust.
#
# glibc: the concrete-python wheel is manylinux_2_28, so the base must have
# glibc >= 2.28. Debian bookworm (glibc 2.36) satisfies this; bullseye would too,
# alpine/musl would not.
# -----------------------------------------------------------------------------
ARG PYTHON_VERSION=3.11
ARG NODE_VERSION=22
ARG BASE_IMAGE=python:${PYTHON_VERSION}-slim-bookworm

# -----------------------------------------------------------------------------
# Stage 0 — OS prerequisites
# -----------------------------------------------------------------------------
# `binutils` is NOT optional: concrete shells out to the system linker when
# lowering a circuit (`ld --shared -o .../sharedlib.so program.module-0.mlir.o`).
# Without it, `model.compile()` dies with `RuntimeError: Can't emit artifacts:
# ... sh: 1: ld: not found` — measured on this image. The `-slim` base has no
# binutils, so every stage that might compile must inherit this one.
FROM ${BASE_IMAGE} AS base
RUN apt-get update \
    && apt-get install -y --no-install-recommends binutils \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# Stage 1 — dependency layers
# -----------------------------------------------------------------------------
FROM base AS deps-runtime

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# CPU-only torch: requirements-core.txt pulls concrete-ml, which hard-requires
# torch==2.3.1. Without this index that resolves to the CUDA build and adds
# ~2.8 GB of nvidia-* wheels that FHE (PBS) execution never touches.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

WORKDIR /build
COPY requirements-core.txt requirements-extras.txt requirements-api.txt ./
# --extra-index-url (not --index-url) so the scientific/FHE wheels still come from
# PyPI; `torch==2.3.1+cpu` exists only on the PyTorch CPU index.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/python -m pip install \
        --extra-index-url "${TORCH_INDEX}" \
        -r requirements-core.txt \
        -r requirements-extras.txt \
        -r requirements-api.txt

# Stage 2 — test/dev layer on top of the same pins
FROM deps-runtime AS deps-dev
COPY requirements-dev.txt ./
RUN /opt/venv/bin/python -m pip install --extra-index-url "${TORCH_INDEX}" -r requirements-dev.txt

# -----------------------------------------------------------------------------
# Stage 2b — Web UI production build (React/Vite)
# -----------------------------------------------------------------------------
# Built in a Node stage so the runtime image carries the compiled SPA only, not
# node_modules. FastAPI serves webui/dist on :8013 (api/webui.py). The dev image
# does not need this: it runs the Vite dev server on :5174 proxying to :8013.
FROM node:${NODE_VERSION}-bookworm-slim AS webui

WORKDIR /webui
COPY webui/package.json webui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY webui ./
RUN npm run build && test -f dist/index.html

# -----------------------------------------------------------------------------
# Stage 3 — runtime image (default target)
# -----------------------------------------------------------------------------
FROM base AS runtime

LABEL org.opencontainers.image.title="hesurrogate" \
      org.opencontainers.image.description="FHE-aware surrogate AutoML (Concrete ML)" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/mghasemi/HESurrogate"

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # PBS execution is CPU-bound and OpenMP/BLAS will oversubscribe vCPUs if left
    # alone. Override per deployment (Phase 6.2 tunes this against worker count).
    OMP_NUM_THREADS=1 \
    # Hunter/override guard: never let a stray PYTHONPATH shadow the venv.
    PYTHONPATH="" \
    # All state lives under one volume: datasets, jobs, logs, bundles, keys, registry,
    # projects, auth and the audit trail (api.config.Settings).
    HESURROGATE_API_HOME=/data

COPY --from=deps-runtime /opt/venv /opt/venv

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY hesurrogate ./hesurrogate
COPY hesurrogate_mcp ./hesurrogate_mcp
COPY api ./api
# The compiled React control plane (Web UI P8.3); api/webui.py serves /app/webui/dist.
COPY --from=webui /webui/dist ./webui/dist
# The Phase-6 single-file dashboard stays the documented fallback (api/webui.py), so it
# must exist in the image or `webui_mode` degrades to "missing" and `/` answers 404.
COPY webui/legacy ./webui/legacy
RUN /opt/venv/bin/python -m pip install --no-deps . \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin hesurrogate \
    && mkdir -p /data \
    && chown -R hesurrogate:hesurrogate /app /data

USER hesurrogate

# Serving defaults that only matter once the API runs. A public evaluation key is tens to
# hundreds of megabytes, so the upload cap is generous but finite; a compile or search job
# gets a hard wall-clock budget (the process-isolated runner enforces it).
ENV HESURROGATE_MAX_EVAL_KEY_MB=512 \
    HESURROGATE_MAX_UPLOAD_MB=256 \
    HESURROGATE_JOB_TIMEOUT_S=3600 \
    HESURROGATE_JOB_ISOLATION=process \
    HESURROGATE_KEY_TTL_HOURS=24

VOLUME ["/data"]
EXPOSE 8013

# Compilation is the smoke check that needs no data: it proves the MLIR
# toolchain and the concrete-python wheel are intact inside the image.
RUN python - <<'PY'
import numpy as np
from concrete.ml.sklearn import LogisticRegression

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(0, 1, size=(20, 3)), rng.normal(3, 1, size=(20, 3))])
y = np.array([0] * 20 + [1] * 20)
model = LogisticRegression(n_bits=4, max_iter=100).fit(X, y)
circuit = model.compile(X)
print("hesurrogate image ok | max bit-width:", circuit.graph.maximum_integer_bit_width())
PY

CMD ["python", "-c", "import hesurrogate, concrete.ml; print('hesurrogate', hesurrogate.__version__, 'ready')"]

# -----------------------------------------------------------------------------
# Stage 4 — dev/test image (what CI and `docker compose run` use)
# -----------------------------------------------------------------------------
FROM deps-dev AS dev

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    PYTHONPATH=""

COPY --from=deps-dev /opt/venv /opt/venv

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY hesurrogate ./hesurrogate
COPY hesurrogate_mcp ./hesurrogate_mcp
COPY api ./api
COPY tests ./tests
# Same reason as the runtime stage: the legacy dashboard is the fallback the API tests
# assert on, and it lives outside the package, so it must be copied explicitly.
COPY webui/legacy ./webui/legacy
RUN /opt/venv/bin/python -m pip install --no-deps -e . \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin hesurrogate \
    && chown -R hesurrogate:hesurrogate /app

USER hesurrogate

CMD ["pytest", "-m", "not fhe_compile and not fhe_execute", "-q"]
