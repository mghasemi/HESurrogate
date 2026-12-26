"""Fast tests for the reproducible Zenodo archive builder (G2.3)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SCRIPT = ROOT / "benchmarks" / "archive_honest_benchmark.py"
RUN_SCRIPT = ROOT / "benchmarks" / "honest_benchmark_run.py"


def _load(name: str, path: Path):
    here = str(path.parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hashes(directory: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def test_stage_and_verify_build_a_self_describing_archive(tmp_path):
    archive = _load("hesurrogate_archive_test", ARCHIVE_SCRIPT)
    out = tmp_path / "staged"
    manifest = archive.stage(out, doi="10.5281/zenodo.9999999", allow_dirty=True)
    report = archive.verify_stage(out)
    assert report["ok"] is True, report["errors"]
    names = {entry["name"] for entry in manifest["upload_files"]}
    assert names == set(archive.UPLOAD_FILES)
    readme = (out / "README.md").read_text(encoding="utf-8")
    payload = json.loads(
        (ROOT / "benchmarks" / "honest_benchmark.json").read_text(encoding="utf-8")
    )
    assert "10.5281/zenodo.9999999" in readme
    assert payload["protocol"]["sha256"] in readme
    assert "benchmarks/honest_benchmark.py --protocol --compact" in readme
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["upload_type"] == "dataset"
    assert metadata["license"] == "mit"
    assert metadata["version"] == archive.ARCHIVE_VERSION
    assert metadata["creators"] == [{"name": "Mehdi Ghasemi"}]
    assert "prereserve_doi" not in metadata
    assert metadata["related_identifiers"]
    # The raw tarball contains the pre-registered snapshot and protocol.
    env = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    assert env["schema"] == archive.ENVIRONMENT_SCHEMA
    assert env["protocol"]["sha256"] == payload["protocol"]["sha256"]
    assert env["doi"] == "10.5281/zenodo.9999999"
    assert env["files"]["benchmarks/honest_benchmark.json"]["bytes"] > 1000
    assert env["regeneration"]["run"].endswith("--run")
    # SHA256SUMS lists every upload file except itself, with matching digests.
    sums = (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in sums if line}
    assert set(listed) == set(archive.UPLOAD_FILES) - {"SHA256SUMS"}
    for name, digest in listed.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_staging_is_deterministic_for_fixed_inputs(tmp_path):
    archive = _load("hesurrogate_archive_test_det", ARCHIVE_SCRIPT)
    first = tmp_path / "a"
    second = tmp_path / "b"
    archive.stage(first, doi="10.5281/zenodo.1234567", allow_dirty=True)
    archive.stage(second, doi="10.5281/zenodo.1234567", allow_dirty=True)
    assert _hashes(first) == _hashes(second)


def test_verify_rejects_tampering(tmp_path):
    archive = _load("hesurrogate_archive_test_verify", ARCHIVE_SCRIPT)
    out = tmp_path / "staged"
    archive.stage(out, doi=None, allow_dirty=True)
    assert archive.verify_stage(out)["ok"] is True
    target = out / "honest-benchmark.md"
    target.write_text(target.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
    report = archive.verify_stage(out)
    assert report["ok"] is False
    assert any("honest-benchmark.md" in error for error in report["errors"])


def test_report_renderer_prints_doi_when_archive_is_attached():
    run_mod = _load("hesurrogate_run_test_archive", RUN_SCRIPT)
    payload = json.loads(
        (ROOT / "benchmarks" / "honest_benchmark.json").read_text(encoding="utf-8")
    )
    payload["archive"] = {
        "doi": "10.5281/zenodo.7654321",
        "doi_url": "https://doi.org/10.5281/zenodo.7654321",
        "record_id": 7654321,
        "conceptrecid": "7000000",
        "zenodo_url": "https://zenodo.org/records/7654321",
        "version": "1.0.1",
        "source_commit": "abcdef1234567",
        "published_utc": "2026-12-26T22:00:00Z",
    }
    docs_text = run_mod.render_report(payload, nav=True)
    assert "10.5281/zenodo.7654321" in docs_text
    assert "https://doi.org/10.5281/zenodo.7654321" in docs_text
    assert "Archived on Zenodo" in docs_text
    # DOI appears without injecting the archive block into the on-disk JSON.
    plain = json.loads(
        (ROOT / "benchmarks" / "honest_benchmark.json").read_text(encoding="utf-8")
    )
    assert "archive" not in plain or plain["archive"].get("doi")
