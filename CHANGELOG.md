# Changelog

All notable changes to HESurrogate are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added — Honest FHE Benchmark (protocol v1.0.1 + measured results, G2.1–G2.2)

- `benchmarks/DESIGN.md` — frozen pre-registered protocol v1.0.1 (`protocol_sha256`
  `9d8c55eb…036d1`; v1.0.1 pre-measurement clarification: one 5-trial search chain per
  model family, pooled to the 20-trial budget): 8 offline tabular datasets (4
  classification, 4 regression), two equal-budget arms (plaintext AutoML → post-hoc
  quantisation/compilation vs simulation-scored `FHESurrogateSearch`), sealed splits,
  simulation-vs-execution divergence, Pareto-frontier definitions and a descriptive
  statistical plan.
- `benchmarks/honest_benchmark.py` — single-command reproducibility and measurement:
  `--protocol`, `--check`, `--run` (also `benchmarks/honest_benchmark_run.py`),
  with pinned dataset/split fingerprints and environment pins; pinned by
  `tests/test_honest_benchmark_protocol.py`.
- Measured snapshot `benchmarks/honest_benchmark.json` + `benchmarks/honest_benchmark.md`
  and the published docs page [`docs/guides/honest-benchmark.md`](docs/guides/honest-benchmark.md):
  mean paired Δ −0.0275 (W/T/L 3/0/5, bootstrap 95 % CI [−0.0606, +0.0024], 0 failures)
  — no evidence of
  HESurrogate superiority under the frozen protocol; frontier counts, encrypted round-trip
  costs and simulation-vs-execution divergence (one 1.0055 absolute / 0.0012 relative
  regression gap on `friedman2`) are reported, with the budget-overrun finding on
  `friedman2` (baseline 442-PBS tree beat the budget-constrained HESurrogate).
- Reproducible archive builder `benchmarks/archive_honest_benchmark.py` (`stage` /
  `verify` / `publish` / `attach`) and Zenodo dataset record
  [10.5281/zenodo.25669296](https://doi.org/10.5281/zenodo.25669296) (raw results,
  protocol, reports, scripts, environment manifest, deterministic tarballs, SHA256SUMS);
  `benchmarks/honest_benchmark_archive.json` records the verified deposit and the DOI is
  cited on the docs page.

## [0.1.0] — 2026-12-26

First public release of the **library** on PyPI and the `linux/amd64` runtime image on
Docker Hub (`mghasemi/hesurrogate`).

### Added

- `hesurrogate.core`: `SplitFHEPipeline` (the client/server FHE boundary), FHE search spaces
  with structural forbidden rules, simulation-scored cross-validation (`fhe="simulate"`),
  `FHESurrogateSearch` and `FHEAML`/`EOA` search, circuit profiling and `FHEObjective`
  budgets.
- `hesurrogate.adapters`: catalogue of compile-able Concrete ML estimators with a structural
  FHE contract, plus PyTorch/Brevitas QAT and ONNX adapters and the TFHE-rs radix gate.
- `hesurrogate.compiler`: calibration, compilation, `DebugArtifacts` capture and the
  release gate comparing plaintext / simulated / encrypted decisions.
- `hesurrogate.bundle`: `.hebundle` schema-v2 packaging (`preprocessor.joblib`,
  `quantized_model.joblib`, `client.zip`, `server.zip`, checksummed manifest),
  architecture-aware `HEModelRegistry`, recompilation hook and optional MLflow export.
- `hesurrogate.explain`: simulation-backed permutation importance, PDP/ALE, SALib
  sensitivity (Sobol/Morris/δ), conformal intervals, fidelity reports and Markdown/JSON/
  LaTeX/PDF/ZIP reports.
- `hesurrogate.runtime`: client cryptographic SDK, server FHE runtime, hybrid multi-segment
  runtime and typed key policy.
- `hesurrogate.federation`: restricted `.modelcard` interchange (no pickle), plaintext
  aggregation (`mean`/`sample_weighted`/`forest_union`) with optional one-shot Gaussian DP,
  client CLI (`hesurrogate-client`) and `.hepayloads` batch containers.
- `hesurrogate_mcp`: MCP tools over the HTTP control plane.
- Repository-host applications (not packaged in the wheel): FastAPI control/serving plane
  (`api/`) and React/Vite Web UI (`webui/`).
- Documentation at <https://hesurrogate.readthedocs.io/en/latest/> and a `linux/amd64`
  Docker image (`mghasemi/hesurrogate`, `docker/Dockerfile`).

### Frozen contracts

- `.hebundle` schema-v2 layout, `ARTIFACT_ROLES` and `configuration.bundle_format_version == 1`
  are frozen for 0.1.x and pinned by `tests/bundle/test_contract_v010.py`.

### Experimental (quarantined) gates

- The Rust crate build gate and the TFHE-rs radix gate are marked `experimental`
  (pytest marker `experimental`, CLI `python benchmarks/interop_gate.py`); release-gating
  CI excludes them so upstream TFHE-rs version skew or a missing Rust toolchain cannot
  fail a release. See [`docs/guides/interoperability.md`](docs/guides/interoperability.md).

### Known limitations

- `linux/arm64` wheels/images are blocked upstream (`concrete-python` publishes no Linux
  aarch64 wheel).
- TFHE-rs radix ciphertext interoperability is blocked upstream (TFHE-rs version skew) and
  rejected by a version-expressed gate.
- Server-side live drift monitoring, encrypted general retraining, heterogeneous stacking
  and recursive encrypted forecasting are excluded by design (client-side SDK hooks cover
  monitoring).

[0.1.0]: https://github.com/mghasemi/HESurrogate/releases/tag/v0.1.0
