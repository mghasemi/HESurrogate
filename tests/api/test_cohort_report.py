"""Cohort EDA report: Markdown, JSON, ZIP archive, PDF gating and linkage section."""

from __future__ import annotations

import io
import json
import shutil
import uuid
import zipfile

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app
from api.reports import cohort_markdown_report

LUATEX = shutil.which("lualatex")


def _frame(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(5.0, 2.0, n),
            "cat": rng.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2]),
            "y": rng.integers(0, 2, size=n),
        }
    )


def _linkage_parent_child() -> tuple[pd.DataFrame, pd.DataFrame]:
    parent = pd.DataFrame(
        {
            "id": list(range(20)),
            "status": ["a"] * 20,
            "x": np.arange(20, dtype=float),
            "y": [index % 2 for index in range(20)],
        }
    )
    child = pd.DataFrame(
        {
            "id": list(range(10)),
            "status": ["a"] * 5 + ["b"] * 5,
            "weight": np.arange(10, dtype=float),
        }
    )
    return parent, child


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


@pytest.fixture()
def task() -> str:
    return f"report-{uuid.uuid4().hex[:8]}"


def _upload(
    client,
    task: str,
    name: str,
    frame: pd.DataFrame,
    *,
    target: str | None = "y",
):
    response = client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data={"name": name, **({"target": target} if target is not None else {})},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_cohort_report_markdown_is_deterministic_and_complete(client, task):
    train = _frame()
    shifted = train.copy()
    shifted["x1"] = shifted["x1"] + 2.0
    _upload(client, task, "train", train)
    _upload(client, task, "shifted", shifted)

    params = {
        "datasets": "train,shifted",
        "seed": 0,
        "include_joint": "true",
        "include_support": "true",
        "n_permutations": 30,
    }
    response = client.get(f"/api/datasets/{task}/cohort-report", params=params)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/markdown")
    markdown = response.text
    assert markdown.startswith("# Cohort EDA report")
    for heading in (
        "## Overview",
        "## Schema",
        "## Marginal comparison",
        "## Joint structure",
        "## Support and novelty",
        "## Claims and limitations",
        "## Provenance",
    ):
        assert heading in markdown
    assert "plaintext" in markdown
    assert "not evidence of equality" in markdown
    assert "`x1`" in markdown
    assert "shifted" in markdown

    body = client.get(
        f"/api/datasets/{task}/cohort-report", params={**params, "fmt": "json"}
    ).json()
    payload = body["payload"]
    first = cohort_markdown_report(payload)
    second = cohort_markdown_report(payload)
    assert first == second
    assert first == body["markdown"]
    assert payload["generated_at"] in first
    assert payload["marginal"]["family_size"] == 3


def test_cohort_report_zip_contains_latex_source_and_linkage_section(client, task):
    parent, child = _linkage_parent_child()
    _upload(client, task, "parent", parent, target="y")
    _upload(client, task, "child", child, target=None)
    params = {
        "datasets": "parent,child",
        "left": "parent",
        "right": "child",
        "left_key": "id",
        "right_key": "id",
        "seed": 0,
    }

    json_response = client.get(
        f"/api/datasets/{task}/cohort-report", params={**params, "fmt": "json"}
    )
    assert json_response.status_code == 200, json_response.text
    body = json_response.json()
    payload = body["payload"]
    assert payload["linkage"]["left"] == "parent"
    assert payload["linkage"]["join"]["joined_rows"] == 10
    markdown = body["markdown"]
    assert "## Linkage" in markdown
    assert "### Inclusion dependencies" in markdown
    assert "### Exact join diagnostics" in markdown
    assert "status" in markdown

    archive_response = client.get(
        f"/api/datasets/{task}/cohort-report", params={**params, "fmt": "zip"}
    )
    assert archive_response.status_code == 200, archive_response.text
    assert archive_response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(archive_response.content)) as archive:
        names = set(archive.namelist())
        assert {
            "report.tex",
            "report.md",
            "results.json",
            "README.txt",
            "sk.sty",
        } <= names
        assert "figures/cohort-pairwise-matrix.pdf" in names
        assert "figures/cohort-top-effects.pdf" in names
        source = archive.read("report.tex").decode("utf-8")
        assert source.startswith("\\documentclass")
        assert "Multi-Dataset Cohort EDA" in source
        archived_payload = json.loads(archive.read("results.json").decode("utf-8"))
        assert archived_payload["linkage"]["join"]["joined_rows"] == 10
        assert archive.read("report.md").decode("utf-8").startswith("# Cohort EDA report")


def test_cohort_report_pdf_is_503_without_lualatex(client, task, monkeypatch):
    frame = _frame(n=60)
    _upload(client, task, "train", frame)
    _upload(client, task, "test", frame.copy())
    monkeypatch.setattr("api.reports.shutil.which", lambda name: None)
    response = client.get(
        f"/api/datasets/{task}/cohort-report",
        params={"datasets": "train,test", "seed": 0, "fmt": "pdf"},
    )
    assert response.status_code == 503
    assert "LuaLaTeX" in response.json()["detail"]


@pytest.mark.skipif(LUATEX is None, reason="LuaLaTeX is not installed")
def test_cohort_report_pdf_compiles(client, task):
    frame = _frame(n=60)
    _upload(client, task, "train", frame)
    _upload(client, task, "test", frame.copy())
    response = client.get(
        f"/api/datasets/{task}/cohort-report",
        params={"datasets": "train,test", "seed": 0, "fmt": "pdf"},
    )
    assert response.status_code == 200, response.text[:400]
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


def test_cohort_report_validation_errors(client, task):
    frame = _frame(n=60)
    _upload(client, task, "train", frame)
    _upload(client, task, "test", frame.copy())

    single = client.get(
        f"/api/datasets/{task}/cohort-report", params={"datasets": "train"}
    )
    assert single.status_code == 422
    assert single.headers.get("X-Reason") == "need-multiple-datasets"

    duplicate = client.get(
        f"/api/datasets/{task}/cohort-report", params={"datasets": "train,train"}
    )
    assert duplicate.status_code == 422
    assert duplicate.headers.get("X-Reason") == "duplicate-datasets"

    unknown = client.get(
        f"/api/datasets/{task}/cohort-report", params={"datasets": "train,nope"}
    )
    assert unknown.status_code == 404

    bad_fmt = client.get(
        f"/api/datasets/{task}/cohort-report",
        params={"datasets": "train,test", "fmt": "docx"},
    )
    assert bad_fmt.status_code == 422

    half_linkage = client.get(
        f"/api/datasets/{task}/cohort-report",
        params={"datasets": "train,test", "left": "train"},
    )
    assert half_linkage.status_code == 422
    assert half_linkage.headers.get("X-Reason") == "invalid-linkage-query"

    missing_key = client.get(
        f"/api/datasets/{task}/cohort-report",
        params={
            "datasets": "train,test",
            "left": "train",
            "right": "test",
            "left_key": "id",
        },
    )
    assert missing_key.status_code == 422
    assert missing_key.headers.get("X-Reason") == "missing-keys"

    unknown_left = client.get(
        f"/api/datasets/{task}/cohort-report",
        params={"datasets": "train,test", "left": "train", "right": "nope"},
    )
    assert unknown_left.status_code == 404


def test_cohort_report_requires_a_target(client):
    task = f"report-{uuid.uuid4().hex[:8]}"
    frame = _frame(n=50)
    _upload(client, task, "train", frame, target=None)
    _upload(client, task, "test", frame.copy(), target=None)
    response = client.get(
        f"/api/datasets/{task}/cohort-report", params={"datasets": "train,test"}
    )
    assert response.status_code == 422
    assert response.headers.get("X-Reason") == "no-target"
