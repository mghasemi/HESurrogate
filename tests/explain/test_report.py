"""The assembled report: statuses, the FHE section, and the file bundle."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from hesurrogate.explain import build_report


@pytest.fixture(scope="module")
def report(tree_pipeline, toy):
    X, y, _ = toy
    return build_report(
        tree_pipeline,
        X,
        y,
        title="Unit-test explainability report",
        pdp_grid=5,
        bins=4,
        local_rows=1,
        sensitivity="morris",
        sensitivity_samples=8,
        conformal=True,
        alpha=0.2,
    )


def test_report_runs_every_requested_diagnostic(report):
    counts = report.counts
    assert counts["diagnostic_failures"] == 0
    assert counts["diagnostics_not_applicable"] == 1  # nested CV was not requested
    names = {entry.name for entry in report.entries}
    assert {"fidelity", "permutation_importance", "partial_dependence", "ale",
            "local_explanations", "sensitivity", "conformal", "nested_cv"} <= names
    assert report.get("nested_cv").status == "by_design"


def test_markdown_carries_the_fhe_configuration_and_scope(report):
    markdown = report.to_markdown()
    assert "## FHE configuration & limitations" in markdown
    assert "programmable bootstraps" in markdown
    assert "`simulate`" in markdown
    assert "Nothing was encrypted" in markdown
    assert "not applicable (by design)" in markdown
    assert '"simulate"' in markdown or "`simulate`" in markdown
    # One section per produced diagnostic.
    for heading in ("Permutation importance", "Accumulated local effects",
                    "Global sensitivity", "Conformal uncertainty"):
        assert f"## {heading}" in markdown


def test_structured_export_is_json_safe(report):
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["counts"]["diagnostic_failures"] == 0
    assert payload["counts"]["diagnostics_not_applicable"] >= 1
    assert payload["mode"] == "simulate"
    assert payload["fhe"]["circuit"]["programmable_bootstrap_count"] >= 0
    statuses = {entry["name"]: entry["status"] for entry in payload["diagnostics"]}
    assert statuses["fidelity"] == "ok"


def test_save_writes_markdown_json_latex_figures_and_zip(report, tmp_path):
    target = tmp_path / "report"
    paths = report.save(target, pdf=False)

    for key in ("markdown", "json", "latex", "zip", "figure:permutation_importance"):
        assert key in paths
        assert Path(paths[key]).exists(), key
    latex = (target / "report.tex").read_text(encoding="utf-8")
    assert latex.startswith(r"\documentclass")
    assert r"\subsection*{FHE configuration and limitations}" in latex

    with zipfile.ZipFile(target / "report.zip") as archive:
        names = archive.namelist()
    assert "report.md" in names and "report.json" in names and "report.tex" in names
    assert any(name.startswith("figures/") for name in names)


def test_save_refuses_to_clobber_and_can_overwrite(report, tmp_path):
    target = tmp_path / "again"
    report.save(target)
    with pytest.raises(FileExistsError, match="not empty"):
        report.save(target)
    report.save(target, overwrite=True)


@pytest.mark.skipif(shutil.which("lualatex") is None, reason="lualatex is not installed")
def test_pdf_export_compiles_with_lualatex(report, tmp_path):
    target = tmp_path / "pdf"
    paths = report.save(target, pdf=True)
    assert "pdf" in paths
    data = (target / "report.pdf").read_bytes()
    assert data.startswith(b"%PDF")
    assert not list(target.glob(".latex-*")), "the temporary build directory must be cleaned"


def test_missing_targets_turn_importance_into_by_design(tree_pipeline, toy):
    X, _, _ = toy
    report = build_report(tree_pipeline, X, y=None, local_rows=0, pdp_grid=4, bins=3)
    assert report.get("permutation_importance").status == "by_design"
    assert report.get("conformal").status == "by_design"
    assert report.get("fidelity").status == "ok"
    assert report.counts["diagnostic_failures"] == 0
