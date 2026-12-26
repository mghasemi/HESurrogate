"""Build, verify and publish the reproducible Zenodo archive (Phase G2.3).

Stages the Honest FHE Benchmark archive (raw run tables, protocol, reports, scripts,
environment manifest, tarballs, README, checksums and Zenodo metadata) into a directory,
deterministically so repeated staging produces identical bytes::

    env -u PYTHONPATH ./.venv/bin/python benchmarks/archive_honest_benchmark.py stage
    env -u PYTHONPATH ./.venv/bin/python benchmarks/archive_honest_benchmark.py verify
    env -u PYTHONPATH ./.venv/bin/python benchmarks/archive_honest_benchmark.py publish \
        --dry-run
    env -u PYTHONPATH ./.venv/bin/python benchmarks/archive_honest_benchmark.py publish \
        --token-file ~/.hermes/profiles/coder/secrets/zenodo_token

The default staging directory is ``benchmarks/archive/`` (git-ignored). ``publish`` uses
the Zenodo legacy deposit API (create → update metadata → upload → publish → verify) with
``Authorization: Bearer <token>``; the token is read from ``--token-file`` or
``ZENODO_TOKEN`` and is never printed or written. After publishing the record, the DOI is
attached to ``benchmarks/honest_benchmark.json`` and the generated Markdown reports are
rewritten with the DOI.

Only the standard library is used here (plus the repo's own report renderer for attach).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_STAGE_DIR = HERE / "archive"
HONEST_JSON = HERE / "honest_benchmark.json"
HONEST_MD = HERE / "honest_benchmark.md"
DESIGN_MD = HERE / "DESIGN.md"
DOCS_REPORT = ROOT / "docs" / "guides" / "honest-benchmark.md"
ARCHIVE_VERSION = "1.0.1"
ARCHIVE_SCHEMA = "hesurrogate-honest-benchmark-archive/1"
ENVIRONMENT_SCHEMA = "hesurrogate-honest-benchmark-environment/1"
ZENODO_BASE = "https://zenodo.org/api"
RECORD_TITLE = (
    f"HESurrogate Honest FHE Benchmark — raw results, protocol and scripts (v{ARCHIVE_VERSION})"
)
REPOSITORY_URL = "https://github.com/mghasemi/HESurrogate"
LICENSE_ID = "mit"

RAW_SOURCES = {
    "benchmarks/honest_benchmark.json": HONEST_JSON,
    "benchmarks/honest_benchmark.md": HONEST_MD,
    "benchmarks/DESIGN.md": DESIGN_MD,
    "docs/guides/honest-benchmark.md": DOCS_REPORT,
}
SCRIPT_SOURCES = [
    "benchmarks/honest_benchmark.py",
    "benchmarks/honest_benchmark_run.py",
    "benchmarks/archive_honest_benchmark.py",
    "tests/test_honest_benchmark_protocol.py",
    "tests/test_honest_benchmark_run.py",
    "tests/test_honest_benchmark_results.py",
    "requirements-core.txt",
    "requirements-dev.txt",
    "requirements.lock.txt",
    "pyproject.toml",
    "MANIFEST.in",
    "LICENSE",
]
LOOSE_FROM_REPO = {
    "DESIGN.md": DESIGN_MD,
    "honest-benchmark.md": HONEST_MD,
    "honest_benchmark.json": HONEST_JSON,
}
TARBALL_RAW = f"raw-results-v{ARCHIVE_VERSION}.tar.gz"
TARBALL_SCRIPTS = f"scripts-v{ARCHIVE_VERSION}.tar.gz"
UPLOAD_FILES = [
    "README.md",
    "DESIGN.md",
    "honest-benchmark.md",
    "honest_benchmark.json",
    "environment.json",
    "metadata.json",
    TARBALL_RAW,
    TARBALL_SCRIPTS,
    "SHA256SUMS",
]
PIN_PACKAGES = [
    "concrete-ml",
    "concrete-python",
    "numpy",
    "scikit-learn",
    "pandas",
    "xgboost",
    "torch",
    "SKSurrogate",
]


class ArchiveError(RuntimeError):
    """Raised when staging, verification or a Zenodo API call fails."""


# --------------------------------------------------------------------- utilities
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - Zenodo's file checksum API uses md5
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    import subprocess

    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_state(allow_dirty: bool) -> dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    commit_date = _git("show", "-s", "--format=%cI", "HEAD")
    commit_ts = int(_git("show", "-s", "--format=%ct", "HEAD"))
    describe = _git("describe", "--tags", "--always", "--long")
    porcelain = _git("status", "--porcelain")
    dirty = bool(porcelain)
    if dirty and not allow_dirty:
        raise ArchiveError(
            "working tree is dirty; commit before staging an archive (or pass --allow-dirty "
            "for a local preview). Dirty paths:\n" + porcelain
        )
    return {
        "commit": commit,
        "commit_date": commit_date,
        "commit_unix": commit_ts,
        "describe": describe,
        "dirty": dirty,
        "repository": REPOSITORY_URL,
    }


def _installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PIN_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _tar_gz_bytes(members: dict[str, bytes], mtime: int) -> bytes:
    """Deterministic ``.tar.gz`` bytes: sorted names, fixed mtime/uid/gid, gzip mtime 0."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(members):
                data = members[name]
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                info.mtime = mtime
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _environment(
    *,
    git: dict[str, Any],
    payload: dict[str, Any],
    protocol_mod: Any,
    doi: str | None,
) -> dict[str, Any]:
    protocol = payload["protocol"]
    run = payload.get("run") or {}
    pooled = (payload.get("summary") or {}).get("pooled") or {}
    source_files: list[str] = sorted(
        set(RAW_SOURCES) | set(SCRIPT_SOURCES) | {"benchmarks/archive_honest_benchmark.py"}
    )
    files: dict[str, dict[str, Any]] = {}
    for relative in source_files:
        path = ROOT / relative
        if not path.exists():
            continue
        data = path.read_bytes()
        files[relative] = {"sha256": _sha256_bytes(data), "bytes": len(data)}
    env: dict[str, Any] = {
        "schema": ENVIRONMENT_SCHEMA,
        "archive_version": ARCHIVE_VERSION,
        "git": git,
        "protocol": {
            "name": protocol["name"],
            "version": protocol["version"],
            "frozen": protocol.get("frozen"),
            "sha256": protocol["sha256"],
            "design_path": "benchmarks/DESIGN.md",
        },
        "benchmark": {
            "snapshot_sha256": _sha256_file(HONEST_JSON),
            "snapshot_bytes": HONEST_JSON.stat().st_size,
            "run_date": run.get("date"),
            "started_utc": run.get("started_utc"),
            "wall_seconds": run.get("wall_seconds"),
            "workers": run.get("workers"),
            "failed_datasets": run.get("failed_datasets"),
            "n_datasets": len(payload.get("datasets") or []),
            "pooled": {
                "mean_delta": pooled.get("mean_delta"),
                "median_delta": pooled.get("median_delta"),
                "win_tie_loss": pooled.get("win_tie_loss"),
                "bootstrap_ci95": pooled.get("bootstrap_ci95"),
                "n_scored": pooled.get("n_scored"),
                "n_failures": pooled.get("n_failures"),
                "h1_superiority": pooled.get("h1_superiority"),
            },
        },
        "host": {
            "platform": (payload.get("host") or {}).get("platform"),
            "python": (payload.get("host") or {}).get("python"),
            "cpu_count": (payload.get("host") or {}).get("cpu_count"),
            "staged_on": {
                "platform": f"{platform.system()}/{platform.machine()}",
                "python": platform.python_version(),
            },
        },
        "environment_pins_declared": dict(protocol_mod.ENVIRONMENT_PINS),
        "environment_pins_installed": _installed_versions(),
        "files": files,
        "regeneration": {
            "install": (
                "uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python "
                "-r requirements-dev.txt && uv pip install --python .venv/bin/python -e . "
                "--no-deps"
            ),
            "protocol": (
                "env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py "
                "--protocol --compact"
            ),
            "check": "env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --check",
            "run": "env -u PYTHONPATH ./.venv/bin/python benchmarks/honest_benchmark.py --run",
            "archive_stage": (
                "env -u PYTHONPATH ./.venv/bin/python benchmarks/archive_honest_benchmark.py stage"
            ),
            "archive_verify": (
                "env -u PYTHONPATH ./.venv/bin/python benchmarks/archive_honest_benchmark.py verify"
            ),
        },
    }
    if doi:
        env["doi"] = doi
    return env


def _metadata(payload: dict[str, Any], doi: str | None) -> dict[str, Any]:
    protocol = payload["protocol"]
    pooled = (payload.get("summary") or {}).get("pooled") or {}
    wtl = pooled.get("win_tie_loss") or {}
    ci = pooled.get("bootstrap_ci95") or [None, None]
    run_date = (payload.get("run") or {}).get("date") or "2026-12-26"
    description = (
        "Reproducible archive of the HESurrogate Honest FHE Benchmark. "
        f"Protocol v{protocol['version']} (frozen {protocol.get('frozen')}; "
        f"protocol_sha256 {protocol['sha256']}) is a pre-registered comparison of "
        "plaintext AutoML followed by post-hoc quantisation/compilation (Baseline) against "
        "simulation-scored, circuit-profile-aware search (HESurrogate) on 8 offline tabular "
        "datasets (4 classification, 4 regression) with identical splits, folds, model "
        "families and search budget (20 trials x 3 folds per dataset and arm). "
        "Measured 2026-12-26: primary sealed-test fhe=\"simulate\" metric paired difference "
        f"mean {pooled.get('mean_delta')}, median {pooled.get('median_delta')}, "
        f"win/tie/loss {wtl.get('wins')}/{wtl.get('ties')}/{wtl.get('losses')}, "
        f"bootstrap 95% CI [{ci[0]}, {ci[1]}], {pooled.get('n_failures')} failures -> "
        "no evidence of HESurrogate superiority under the pre-registered decision rule. "
        "Includes the raw run table (JSON), measured reports, the protocol document, "
        "environment manifest with file SHA-256 checksums, pinned requirement files, "
        "scripts/tests, deterministic tarballs and SHA256SUMS. Encrypted execution was "
        "measured on 5 rows x 2 keygens per finalist; simulation, clear and encrypted "
        "numbers are labelled separately. "
        f"Source repository: {REPOSITORY_URL} (commit attached in README.md/environment.json)."
    )
    metadata: dict[str, Any] = {
        "title": RECORD_TITLE,
        "upload_type": "dataset",
        "publication_date": run_date,
        "description": description,
        "creators": [{"name": "Mehdi Ghasemi"}],
        "keywords": [
            "fhe",
            "concrete ml",
            "automl",
            "benchmark",
            "tabular classification",
            "regression",
            "privacy-preserving machine learning",
            "hyperparameter optimization",
        ],
        "license": LICENSE_ID,
        "version": ARCHIVE_VERSION,
        "access_right": "open",
        "related_identifiers": [
            {
                "identifier": REPOSITORY_URL,
                "relation": "isDescribedBy",
                "scheme": "url",
            },
            {
                "identifier": f"{REPOSITORY_URL}/tree/{_git('rev-parse', 'HEAD')}",
                "relation": "isDerivedFrom",
                "scheme": "url",
            },
        ],
    }
    if doi:
        # The reserved DOI is embedded in README.md/environment.json, never in the
        # metadata payload sent to Zenodo (the API rejects response-only fields).
        pass
    return metadata


def _readme(
    *,
    payload: dict[str, Any],
    env: dict[str, Any],
    metadata: dict[str, Any],
    files: list[dict[str, Any]],
    doi: str | None,
) -> str:
    protocol = payload["protocol"]
    pooled = (payload.get("summary") or {}).get("pooled") or {}
    wtl = pooled.get("win_tie_loss") or {}
    git = env["git"]
    lines: list[str] = []
    lines.append(f"# {RECORD_TITLE}")
    lines.append("")
    if doi:
        lines.append(f"**DOI (this record):** [`{doi}`](https://doi.org/{doi})")
    lines.append(
        f"**Protocol:** v{protocol['version']} · `protocol_sha256` "
        f"`{protocol['sha256']}` · frozen {protocol.get('frozen')}"
    )
    lines.append(
        f"**Source:** `{git['repository']}` at commit `{git['commit']}` "
        f"(`{git['describe']}`, dirty: {git['dirty']}), commit date {git['commit_date']}"
    )
    lines.append(
        f"**Measured:** {payload['run']['date']} on `{env['host']['platform']}` "
        f"with Python {env['host']['python']} ({payload['run'].get('wall_seconds')} s wall, "
        f"{payload['run'].get('workers')} workers, "
        f"{pooled.get('n_failures')} failed datasets)"
    )
    lines.append(
        "**License:** MIT (see `LICENSE` inside the scripts tarball and the repository)."
    )
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    h1_text = (
        "superiority supported" if pooled.get("h1_superiority") else "no evidence of superiority"
    )
    lines.append(
        "Primary endpoint: sealed-test `balanced_accuracy` (classification) / `R²` "
        "(regression) in `fhe=\"simulate\"` mode; paired Δ = HESurrogate − Baseline. "
        f"Mean Δ **{pooled.get('mean_delta'):.4f}**, median Δ "
        f"**{pooled.get('median_delta'):.4f}**, W/T/L "
        f"**{wtl.get('wins')}/{wtl.get('ties')}/{wtl.get('losses')}**, bootstrap 95% CI "
        f"**[{pooled.get('bootstrap_ci95')[0]:.4f}, "
        f"{pooled.get('bootstrap_ci95')[1]:.4f}]** → **{h1_text}**."
    )
    lines.append("")
    lines.append("## Contents")
    lines.append("")
    lines.append("| File | Source path in repo | Bytes | SHA-256 |")
    lines.append("| :--- | :--- | ---: | :--- |")
    source_map = {
        "DESIGN.md": "benchmarks/DESIGN.md",
        "honest-benchmark.md": "benchmarks/honest_benchmark.md",
        "honest_benchmark.json": "benchmarks/honest_benchmark.json",
        "environment.json": "(generated by archive_honest_benchmark.py)",
        "metadata.json": "(generated Zenodo deposit metadata)",
        "README.md": "(this file)",
        TARBALL_RAW: "(deterministic tarball of raw results + protocol + reports)",
        TARBALL_SCRIPTS: "(deterministic tarball of scripts, tests, lockfiles, env manifest)",
        "SHA256SUMS": "(checksums of all uploaded files except itself)",
    }
    for entry in files:
        lines.append(
            f"| `{entry['name']}` | {source_map.get(entry['name'], '—')} | "
            f"{entry['bytes']:,} | `{entry['sha256']}` |"
        )
    lines.append("")
    lines.append("## Raw result table (`honest_benchmark.json`)")
    lines.append("")
    lines.append("- `protocol`: name, version, frozen date, `protocol_sha256`.")
    lines.append("- `datasets[]` (8, frozen order): `name`, `task`, `n_rows`, `n_features`, seeds,")
    lines.append("  `baseline` and `hesurrogate` arms — each with `families` (5 trials each), "
                 "`selected`, `finalist` (sealed-test metrics in `float`/`clear`/`simulate`, "
                 "two compile repeats, circuit profiles), `sweep` (baseline post-hoc n_bits "
                 "sweep) and `execution` (5 rows × 2 keygens: keygen time, evaluation-key "
                 "bytes, ciphertext bytes/row, encrypt/evaluate/decrypt latency, divergence).")
    lines.append("- `frontier`: non-dominated development-CV points per objective pair "
                 "(`accuracy_vs_latency`, `accuracy_vs_bit_width`, `accuracy_vs_bootstraps`, "
                 "`accuracy_vs_key_material`) for both arms.")
    lines.append("- `summary`: paired deltas, pooled statistics with bootstrap CI, per-task "
                 "breakdown, simulation-vs-execution divergence rows and failure list.")
    lines.append("")
    lines.append("## Environment pins")
    lines.append("")
    lines.append("| Package | Declared | Installed at staging |")
    lines.append("| :--- | :--- | :--- |")
    declared = env["environment_pins_declared"]
    installed = env["environment_pins_installed"]
    for name in ("python", *PIN_PACKAGES, "platform"):
        if name == "python":
            lines.append(
                f"| python | {declared.get('python')} | "
                f"{env['host']['staged_on']['python']} |"
            )
        elif name == "platform":
            lines.append(
                f"| platform | {declared.get('platform')} | "
                f"{env['host']['staged_on']['platform']} |"
            )
        else:
            lines.append(
                f"| {name} | {declared.get(name)} | {installed.get(name)} |"
            )
    lines.append("")
    lines.append("## Reproducing from scratch")
    lines.append("")
    lines.append("```bash")
    lines.append(env["regeneration"]["install"])
    lines.append(env["regeneration"]["protocol"])
    lines.append(env["regeneration"]["check"])
    lines.append(env["regeneration"]["run"])
    lines.append(env["regeneration"]["archive_stage"])
    lines.append("```")
    lines.append("")
    lines.append(
        "`--check` verifies the dataset/split fingerprints and installed pins; `--run` "
        "reproduces the two equal-budget arms and rewrites the raw JSON and Markdown reports."
    )
    lines.append("")
    lines.append("## Reading the numbers")
    lines.append("")
    lines.append("- **Modes are never conflated.** `float` is the unquantised reference, "
                 "`clear` the quantised graph with FHE disabled, `simulate` the compiled "
                 "circuit replayed without encryption, `execute` a real client/server "
                 "encrypted round trip.")
    lines.append("- **Encrypted coverage is partial by design:** 5 deterministic test rows × "
                 "2 independent keygens per finalist under a 7 GB memory guard.")
    lines.append("- **Compile-time nondeterminism** affects simulate scores; finalists were "
                 "compiled twice and both repeats are stored. Search candidates were "
                 "compiled once per fold.")
    lines.append("- **HESurrogate is budget-constrained** (`max_bit_width=24`, "
                 "`max_bootstrap_count=128`); the baseline post-hoc compile has no circuit "
                 "budget. The report records the budget-overrun finding on `friedman2`.")
    lines.append("- **n = 8 datasets**; the bootstrap CI is descriptive and no significance "
                 "claim is made.")
    cited = f" DOI: {doi}." if doi else ""
    lines.append(
        f"\n**Citation:** Ghasemi, M. ({payload['run']['date'][:4]}). "
        f"{RECORD_TITLE}. Zenodo.{cited} Protocol v{protocol['version']}, "
        f"protocol_sha256 {protocol['sha256']}."
    )
    return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------------- staging
def stage(
    out_dir: str | Path | None = None,
    *,
    doi: str | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Stage all archive artifacts into ``out_dir`` (deterministically for fixed inputs)."""
    out = Path(out_dir) if out_dir is not None else DEFAULT_STAGE_DIR
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    import honest_benchmark as protocol_mod

    git = _git_state(allow_dirty)
    payload = json.loads(HONEST_JSON.read_text(encoding="utf-8"))
    env = _environment(git=git, payload=payload, protocol_mod=protocol_mod, doi=doi)
    env_bytes = (json.dumps(env, indent=2, sort_keys=True) + "\n").encode("utf-8")
    metadata = _metadata(payload, doi)
    metadata_bytes = (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")

    raw_members = {relative: path.read_bytes() for relative, path in RAW_SOURCES.items()}
    raw_members["benchmarks/honest_benchmark.json"] = HONEST_JSON.read_bytes()
    scripts_members: dict[str, bytes] = {}
    for relative in SCRIPT_SOURCES:
        scripts_members[relative] = (ROOT / relative).read_bytes()
    scripts_members["environment.json"] = env_bytes
    raw_tar = _tar_gz_bytes(raw_members, git["commit_unix"])
    scripts_tar = _tar_gz_bytes(scripts_members, git["commit_unix"])

    for name, path in LOOSE_FROM_REPO.items():
        (out / name).write_bytes(path.read_bytes())
    (out / "environment.json").write_bytes(env_bytes)
    (out / "metadata.json").write_bytes(metadata_bytes)
    (out / TARBALL_RAW).write_bytes(raw_tar)
    (out / TARBALL_SCRIPTS).write_bytes(scripts_tar)

    entries: list[dict[str, Any]] = []
    for name in (
        "DESIGN.md",
        "honest-benchmark.md",
        "honest_benchmark.json",
        "environment.json",
        "metadata.json",
        TARBALL_RAW,
        TARBALL_SCRIPTS,
    ):
        data = (out / name).read_bytes()
        entries.append({"name": name, "bytes": len(data), "sha256": _sha256_bytes(data)})
    readme_bytes = _readme(
        payload=payload, env=env, metadata=metadata, files=entries, doi=doi
    ).encode("utf-8")
    (out / "README.md").write_bytes(readme_bytes)
    entries.append(
        {"name": "README.md", "bytes": len(readme_bytes), "sha256": _sha256_bytes(readme_bytes)}
    )
    by_name = {entry["name"]: entry for entry in entries}
    entries_ordered = [by_name[name] for name in UPLOAD_FILES if name in by_name]
    sums_lines = [
        f"{entry['sha256']}  {entry['name']}"
        for entry in entries_ordered
        if entry["name"] != "SHA256SUMS"
    ]
    sorted_sums = sorted(sums_lines, key=lambda line: line.split("  ", 1)[1])
    sums_bytes = ("\n".join(sorted_sums) + "\n").encode("utf-8")
    (out / "SHA256SUMS").write_bytes(sums_bytes)
    entries_ordered.append(
        {"name": "SHA256SUMS", "bytes": len(sums_bytes), "sha256": _sha256_bytes(sums_bytes)}
    )
    manifest = {
        "schema": ARCHIVE_SCHEMA,
        "archive_version": ARCHIVE_VERSION,
        "out_dir": str(out),
        "doi": doi,
        "upload_files": entries_ordered,
        "metadata": metadata,
        "git": {
            "commit": git["commit"],
            "describe": git["describe"],
            "dirty": git["dirty"],
        },
    }
    return manifest


def verify_stage(out_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify a staged directory against its ``SHA256SUMS`` and required-file list."""
    out = Path(out_dir) if out_dir is not None else DEFAULT_STAGE_DIR
    errors: list[str] = []
    sums_path = out / "SHA256SUMS"
    if not sums_path.exists():
        return {"ok": False, "errors": [f"missing {sums_path}"], "checked": 0}
    listed = set()
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        digest, _, name = raw_line.partition("  ")
        listed.add(name)
        path = out / name
        if not path.exists():
            errors.append(f"missing staged file {name}")
            continue
        actual = _sha256_file(path)
        if actual != digest:
            errors.append(f"sha256 mismatch for {name}: {actual} != {digest}")
    for name in UPLOAD_FILES:
        if name != "SHA256SUMS" and name not in listed:
            errors.append(f"{name} is not listed in SHA256SUMS")
        if not (out / name).exists():
            errors.append(f"missing required upload file {name}")
    # Check tarballs load and contain expected members.
    required_tar = {
        TARBALL_RAW: {
            "benchmarks/honest_benchmark.json",
            "benchmarks/honest_benchmark.md",
            "benchmarks/DESIGN.md",
            "docs/guides/honest-benchmark.md",
        },
        TARBALL_SCRIPTS: {
            "benchmarks/honest_benchmark.py",
            "benchmarks/honest_benchmark_run.py",
            "benchmarks/archive_honest_benchmark.py",
            "tests/test_honest_benchmark_protocol.py",
            "tests/test_honest_benchmark_run.py",
            "tests/test_honest_benchmark_results.py",
            "requirements.lock.txt",
            "pyproject.toml",
            "environment.json",
        },
    }
    for tar_name, expected in required_tar.items():
        tar_path = out / tar_name
        if not tar_path.exists():
            continue
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                names = set(tar.getnames())
            missing = sorted(expected - names)
            if missing:
                errors.append(f"{tar_name} missing members: {missing}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{tar_name} unreadable: {exc}")
    # metadata.json sanity: no null creators, no prereserve_doi, has license/title.
    meta_path = out / "metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not meta.get("title") or meta.get("upload_type") != "dataset":
                errors.append("metadata.json missing title/upload_type=dataset")
            if "prereserve_doi" in meta:
                errors.append("metadata.json must not carry prereserve_doi")
            if any(
                value is None
                for creator in meta.get("creators", [])
                for value in creator.values()
            ):
                errors.append("metadata.json creators contain null values")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"metadata.json unreadable: {exc}")
    return {"ok": not errors, "errors": errors, "checked": len(listed)}


# ----------------------------------------------------------------------- Zenodo
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


def _http(
    method: str,
    url: str,
    *,
    token: str | None = None,
    json_body: dict[str, Any] | None = None,
    file_path: Path | None = None,
    timeout: float = 120.0,
    follow_redirects: bool = True,
) -> tuple[int, Any]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if file_path is not None:
        data = file_path.read_bytes()
        headers["Content-Type"] = "application/octet-stream"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    opener = (
        urllib.request.build_opener()
        if follow_redirects
        else urllib.request.build_opener(_NoRedirect)
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read()
            status = getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        body = exc.read() if hasattr(exc, "read") else b""
        status = exc.code
    parsed: Any = None
    if body:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception:  # noqa: BLE001 - return raw text for diagnostics
            parsed = body.decode("utf-8", errors="replace")[:500]
    return status, parsed


def _expect(status: int, allowed: tuple[int, ...], what: str, payload: Any) -> Any:
    if status not in allowed:
        raise ArchiveError(f"{what} failed: HTTP {status}: {payload!r}"[:500])
    return payload


def _deposit_upload(
    base_url: str,
    token: str,
    out: Path,
    metadata: dict[str, Any],
    *,
    restage_on_doi: bool = True,
) -> dict[str, Any]:
    status, created = _http(
        "POST", f"{base_url}/deposit/depositions", token=token, json_body={"metadata": metadata}
    )
    _expect(status, (201, 200), "create Zenodo draft", created)
    record_id = created["id"]
    conceptrecid = created.get("conceptrecid")
    bucket = (created.get("links") or {}).get("bucket")
    if not bucket:
        raise ArchiveError("Zenodo create response has no links.bucket")
    reserved = ((created.get("metadata") or {}).get("prereserve_doi") or {}).get("doi")
    doi = reserved or f"10.5281/zenodo.{record_id}"
    if restage_on_doi and reserved:
        stage(out, doi=doi, allow_dirty=False)
        metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    status, updated = _http(
        "PUT",
        f"{base_url}/deposit/depositions/{record_id}",
        token=token,
        json_body={"metadata": metadata},
    )
    _expect(status, (200, 201), "update Zenodo metadata", updated)
    uploaded: list[dict[str, Any]] = []
    for name in UPLOAD_FILES:
        if name == "SHA256SUMS":
            continue
        path = out / name
        if not path.exists():
            raise ArchiveError(f"staged file missing before upload: {name}")
        status, response = _http(
            "PUT", f"{bucket}/{urllib.parse.quote(name)}", token=token, file_path=path
        )
        _expect(status, (200, 201), f"upload {name}", response)
        remote_md5 = str((response or {}).get("checksum", "")).split(":")[-1]
        local_md5 = _md5_file(path)
        if remote_md5 and remote_md5 != local_md5:
            raise ArchiveError(f"upload checksum mismatch for {name}")
        uploaded.append(
            {
                "name": name,
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
                "md5": local_md5,
                "zenodo_checksum": (response or {}).get("checksum"),
            }
        )
    upload_sums = out / "SHA256SUMS"
    status, response = _http(
        "PUT",
        f"{bucket}/{urllib.parse.quote('SHA256SUMS')}",
        token=token,
        file_path=upload_sums,
    )
    _expect(status, (200, 201), "upload SHA256SUMS", response)
    uploaded.append(
        {
            "name": "SHA256SUMS",
            "bytes": upload_sums.stat().st_size,
            "sha256": _sha256_file(upload_sums),
            "md5": _md5_file(upload_sums),
            "zenodo_checksum": (response or {}).get("checksum"),
        }
    )
    status, published = _http(
        "POST",
        f"{base_url}/deposit/depositions/{record_id}/actions/publish",
        token=token,
    )
    _expect(status, (202, 200, 201), "publish Zenodo record", published)
    state = None
    deposit = created
    for _ in range(60):
        status, deposit = _http(
            "GET", f"{base_url}/deposit/depositions/{record_id}", token=token
        )
        _expect(status, (200,), "poll Zenodo deposit", deposit)
        state = (deposit or {}).get("state")
        if state == "done":
            break
        time.sleep(5.0)
    if state != "done":
        raise ArchiveError(f"Zenodo deposit did not reach state=done (got {state!r})")
    return {
        "record_id": record_id,
        "conceptrecid": conceptrecid,
        "doi": doi,
        "bucket": bucket,
        "uploaded": uploaded,
        "deposit": deposit,
    }


def _verify_public(record_id: str, doi: str, base_url: str) -> dict[str, Any]:
    status, record = _http("GET", f"{base_url}/records/{record_id}", follow_redirects=True)
    if status != 200:
        raise ArchiveError(f"public record verification failed: HTTP {status}")
    files = []
    raw_files = (record or {}).get("files") or []
    if isinstance(raw_files, dict):
        raw_files = raw_files.get("entries") or list(raw_files.values())
    for entry in raw_files:
        files.append(
            {
                "name": entry.get("key") or entry.get("filename"),
                "size": entry.get("size") or entry.get("filesize"),
                "checksum": entry.get("checksum"),
            }
        )
    doi_status, _ = _http(
        "HEAD", f"https://doi.org/{doi}", follow_redirects=False, timeout=60.0
    )
    if doi_status not in (301, 302, 303, 307, 308):
        raise ArchiveError(f"doi.org redirect check failed: HTTP {doi_status}")
    return {
        "public_record_status": status,
        "doi_status": doi_status,
        "files": files,
        "title": (record or {}).get("metadata", {}).get("title"),
        "version": (record or {}).get("metadata", {}).get("version"),
    }


def _load_token(token_file: str | None) -> str:
    if token_file:
        path = Path(token_file).expanduser()
        if not path.exists():
            raise ArchiveError(f"token file not found: {path}")
        token = path.read_text(encoding="utf-8").strip()
    else:
        token = os.environ.get("ZENODO_TOKEN", "").strip()
    if not token:
        raise ArchiveError(
            "no Zenodo token: pass --token-file PATH (chmod 600) or set ZENODO_TOKEN. "
            "Create a personal access token with deposit:write scope at "
            "zenodo.org → Account settings → Personal access tokens."
        )
    return token


def attach_archive(archive_record: dict[str, Any]) -> None:
    """Attach DOI metadata to the benchmark JSON and regenerate the Markdown reports."""
    sys.path.insert(0, str(HERE))
    import honest_benchmark_run as run_mod

    payload = json.loads(HONEST_JSON.read_text(encoding="utf-8"))
    payload["archive"] = {
        "doi": archive_record["doi"],
        "doi_url": archive_record["doi_url"],
        "record_id": archive_record["record_id"],
        "conceptrecid": archive_record.get("conceptrecid"),
        "zenodo_url": archive_record["zenodo_url"],
        "version": archive_record["version"],
        "source_commit": archive_record["source_commit"],
        "published_utc": archive_record["published_utc"],
    }
    HONEST_JSON.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    HONEST_MD.write_text(run_mod.render_report(payload, nav=False), encoding="utf-8")
    if DOCS_REPORT.parent.exists():
        DOCS_REPORT.write_text(run_mod.render_report(payload, nav=True), encoding="utf-8")


def publish(
    out_dir: str | Path | None = None,
    *,
    token_file: str | None = None,
    base_url: str = ZENODO_BASE,
    restage_on_doi: bool = True,
) -> dict[str, Any]:
    """Create, upload and publish the staged archive on Zenodo, then verify it."""
    out = Path(out_dir) if out_dir is not None else DEFAULT_STAGE_DIR
    token = _load_token(token_file)
    git = _git_state(allow_dirty=False)
    payload = json.loads(HONEST_JSON.read_text(encoding="utf-8"))
    provisional_doi = None
    stage(out, doi=provisional_doi, allow_dirty=False)
    verification = verify_stage(out)
    if not verification["ok"]:
        raise ArchiveError(f"staging verification failed: {verification['errors']}")
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    result = _deposit_upload(
        base_url, token, out, metadata, restage_on_doi=restage_on_doi
    )
    # Final verification of the staged files against the re-staged directory.
    final_verify = verify_stage(out)
    if not final_verify["ok"]:
        raise ArchiveError(f"post-restage verification failed: {final_verify['errors']}")
    public = _verify_public(str(result["record_id"]), result["doi"], base_url)
    doi = result["doi"]
    published_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    archive_record: dict[str, Any] = {
        "schema": ARCHIVE_SCHEMA,
        "version": ARCHIVE_VERSION,
        "title": RECORD_TITLE,
        "doi": doi,
        "doi_url": f"https://doi.org/{doi}",
        "record_id": result["record_id"],
        "conceptrecid": result.get("conceptrecid"),
        "zenodo_url": f"https://zenodo.org/records/{result['record_id']}",
        "publication_date": (metadata.get("publication_date")),
        "published_utc": published_utc,
        "source_commit": git["commit"],
        "source_describe": git["describe"],
        "protocol": {
            "version": payload["protocol"]["version"],
            "sha256": payload["protocol"]["sha256"],
        },
        "uploaded_files": result["uploaded"],
        "verification": public,
        "base_url": base_url,
    }
    archive_path = HERE / "honest_benchmark_archive.json"
    archive_path.write_text(
        json.dumps(archive_record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    attach_archive(archive_record)
    return archive_record


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="archive_honest_benchmark.py",
        description="Stage, verify and publish the Honest FHE Benchmark Zenodo archive.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_stage = sub.add_parser("stage", help="build the deterministic staging directory")
    p_stage.add_argument(
        "--out", default=None, help="staging directory (default benchmarks/archive/)"
    )
    p_stage.add_argument("--doi", default=None, help="DOI to embed in README/environment")
    p_stage.add_argument(
        "--allow-dirty", action="store_true", help="allow staging a dirty tree (preview only)"
    )
    p_verify = sub.add_parser("verify", help="verify staged checksums and members")
    p_verify.add_argument("--out", default=None)
    p_pub = sub.add_parser("publish", help="create/upload/publish on Zenodo and verify")
    p_pub.add_argument("--out", default=None)
    p_pub.add_argument("--token-file", default=None)
    p_pub.add_argument("--base-url", default=ZENODO_BASE)
    p_pub.add_argument(
        "--dry-run", action="store_true", help="stage and print metadata/upload plan only"
    )
    p_pub.add_argument(
        "--no-restage-on-doi",
        action="store_true",
        help="keep the staged files created before the draft (DOI absent from README)",
    )
    p_attach = sub.add_parser("attach", help="re-attach an existing archive record to JSON/report")
    p_attach.add_argument(
        "--record", default=str(HERE / "honest_benchmark_archive.json")
    )
    args = parser.parse_args(argv)
    if args.command == "stage":
        manifest = stage(args.out, doi=args.doi, allow_dirty=args.allow_dirty)
        print(
            json.dumps(
                {
                    "out_dir": manifest["out_dir"],
                    "doi": manifest["doi"],
                    "upload_files": [
                        {"name": e["name"], "bytes": e["bytes"], "sha256": e["sha256"]}
                        for e in manifest["upload_files"]
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "verify":
        report = verify_stage(args.out)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1
    if args.command == "publish":
        if args.dry_run:
            out = Path(args.out) if args.out else DEFAULT_STAGE_DIR
            manifest = stage(out, doi=None, allow_dirty=False)
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "out_dir": manifest["out_dir"],
                        "upload_files": [
                            {
                                "name": e["name"],
                                "bytes": e["bytes"],
                                "sha256": e["sha256"],
                            }
                            for e in manifest["upload_files"]
                        ],
                        "metadata": manifest["metadata"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        record = publish(
            args.out,
            token_file=args.token_file,
            base_url=args.base_url,
            restage_on_doi=not args.no_restage_on_doi,
        )
        print(
            json.dumps(
                {
                    "doi": record["doi"],
                    "record_id": record["record_id"],
                    "zenodo_url": record["zenodo_url"],
                    "verified": record["verification"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "attach":
        record = json.loads(Path(args.record).read_text(encoding="utf-8"))
        attach_archive(record)
        print(f"attached {record['doi']} to benchmark JSON and reports")
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
