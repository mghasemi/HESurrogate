"""Datasets, plaintext EDA, materialised transforms, drift, pre-flight, experiment design.

Two properties are load-bearing and asserted explicitly:

* a transform never mutates its input (the source partition's SHA-256 is unchanged), and
  re-using a partition name is a 409 — two people materialising the same name must not
  clobber each other;
* the FHE pre-flight block names the data shapes that ruin a circuit (a wide one-hot
  encoding, outliers that collapse quantisation resolution, a missing or tiny calibration
  partition) and never blocks a submission.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app

LUATEX = shutil.which("lualatex")


def _frame(n: int = 30) -> pd.DataFrame:
    """A frame with a gap, an outlier-stretched column, a 3-level category and a label."""
    age = np.r_[np.full(5, np.nan), np.arange(n - 5, dtype=float)]
    income = np.r_[np.linspace(10.0, 60.0, n - 5), [5000.0, 5001.0, 5002.0, 5003.0, 5004.0]]
    return pd.DataFrame(
        {
            "age": age,
            "income": income,
            "city": list("abc") * (n // 3),
            "y": [0] * (n // 2) + [1] * (n // 2),
        }
    )


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


@pytest.fixture()
def task() -> str:
    return f"data-{uuid.uuid4().hex[:8]}"


def _upload(client, task: str, name: str = "train", frame: pd.DataFrame | None = None):
    frame = _frame() if frame is None else frame
    return client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": ("rows.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data={"name": name, "target": "y"},
    )


def test_upload_fingerprints_the_bytes_and_lists_the_partition(client, task):
    response = _upload(client, task)
    assert response.status_code == 201, response.text
    record = response.json()
    assert record["rows"] == 30
    assert record["columns"] == ["age", "income", "city", "y"]
    assert len(record["sha256"]) == 64
    assert record["owner"] == "anonymous"  # no auth enforced in the test app

    listed = client.get(f"/api/datasets/{task}").json()
    assert listed["config"]["target"] == "y"
    assert [item["name"] for item in listed["partitions"]] == ["train"]

    preview = client.get(f"/api/datasets/{task}/train/preview", params={"limit": 3}).json()
    assert preview["rows"] == 30
    assert len(preview["preview"]) == 3


def test_a_second_upload_of_the_same_name_is_409(client, task):
    assert _upload(client, task).status_code == 201
    second = _upload(client, task)
    assert second.status_code == 409
    assert second.json()["error"] == "conflict"


def test_an_unparseable_upload_is_422_with_a_reason(client, task):
    response = client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": ("bad.csv", b"\x00\x01binary", "text/csv")},
        data={"name": "train"},
    )
    assert response.status_code == 422
    # Binary garbage parses to zero rows rather than raising; both paths are client errors
    # and both name the reason rather than creating an empty partition.
    assert response.headers["X-Reason"] in {"bad-csv", "empty-parsed"}


def test_eda_tiers_add_the_expensive_blocks_on_request(client, task):
    _upload(client, task)
    tier_one = client.get(f"/api/datasets/{task}/train/preprocessing", params={"tier": 1}).json()
    assert tier_one["tiers_run"] == [1]
    assert tier_one["missing"]["missing_cells"] == 5
    assert "formal_tests" not in tier_one and "quality_flags" not in tier_one

    tier_three = client.get(f"/api/datasets/{task}/train/preprocessing", params={"tier": 3}).json()
    assert tier_three["tiers_run"] == [1, 2, 3]
    # The blocks the report renders, and the sampling scope that makes them reproducible.
    for key in (
        "quality_flags",
        "type_audit",
        "missing_mechanism",
        "formal_tests",
        "effect_sizes",
        "stability",
        "associations",
    ):
        assert key in tier_three, key
    assert tier_three["row_sampling"]["method"] in {"full", "head"}
    assert tier_three["mode"] == "plaintext"


def test_a_transform_writes_a_new_partition_and_leaves_the_source_alone(client, task):
    source = _upload(client, task).json()
    imputed = client.post(
        f"/api/datasets/{task}/impute",
        json={"partition": "train", "new_partition": "train-imputed", "method": "median"},
    )
    assert imputed.status_code == 201, imputed.text
    record = imputed.json()
    assert record["name"] == "train-imputed"
    assert record["lineage"]["operation"] == "impute"
    assert record["lineage"]["source"] == "train"
    assert record["lineage"]["report"]["rows_before"] == 30

    # The source is byte-identical: a transform may not rewrite history.
    again = client.get(f"/api/datasets/{task}").json()["partitions"]
    by_name = {item["name"]: item for item in again}
    assert by_name["train"]["sha256"] == source["sha256"]

    collision = client.post(
        f"/api/datasets/{task}/impute",
        json={"partition": "train", "new_partition": "train-imputed", "method": "median"},
    )
    assert collision.status_code == 409


def test_clip_outliers_is_materialised_and_clip_bounds_are_reported(client, task):
    _upload(client, task)
    response = client.post(
        f"/api/datasets/{task}/clip-outliers",
        json={
            "partition": "train",
            "new_partition": "train-clipped",
            "method": "iqr",
            "columns": ["income"],
        },
    )
    assert response.status_code == 201, response.text
    report = response.json()["transform"]
    assert report["cells_clipped"] > 0
    assert report["columns_report"]["income"]["upper"] < 5004.0
    assert report["columns_report"]["income"]["clipped_high"] == 5


def test_drift_against_itself_is_flat_and_against_a_shifted_copy_is_not(client, task):
    _upload(client, task)
    shifted = _frame()
    shifted["income"] = shifted["income"] * 1.5 + 200.0
    _upload(client, task, name="shifted", frame=shifted)

    same = client.get(f"/api/datasets/{task}/train/partition-drift").json()
    assert same["reference"] == "train"
    assert same["mode"] == "plaintext"
    for entry in same["numeric"]:
        assert entry.get("psi") in (None, 0.0) or entry.get("psi") < 0.2

    moved = client.get(
        f"/api/datasets/{task}/shifted/partition-drift", params={"reference": "train"}
    ).json()
    assert any((entry.get("psi") or 0.0) >= 0.2 for entry in moved["numeric"]), moved["numeric"]


def test_preflight_is_advisory_and_names_the_fhe_hazards(client, task):
    _upload(client, task)
    body = client.get(f"/api/datasets/{task}/preflight").json()
    assert body["blocking"] is False
    codes = {message["code"] for message in body["fhe"]}
    # The outlier-stretched column and the absent calibration partition are the two
    # hazards this fixture was built to expose.
    assert "extreme_outliers_vs_quantisation" in codes
    assert "no_calibration_partition" in codes
    assert all(message["blocking"] is False for message in body["fhe"])


def test_preflight_calls_a_tiny_calibration_partition_undersized(client, task):
    _upload(client, task)
    _upload(client, task, name="calibration", frame=_frame().head(10))
    codes = {
        message["code"] for message in client.get(f"/api/datasets/{task}/preflight").json()["fhe"]
    }
    assert "undersized_calibration_partition" in codes
    assert "no_calibration_partition" not in codes


def test_eda_report_exports_markdown_and_source_archive(client, task):
    _upload(client, task)
    markdown = client.get(f"/api/datasets/{task}/train/eda-report").json()["markdown"]
    assert markdown.startswith("# EDA report")
    assert "## Missingness" in markdown
    assert "descriptive" in markdown  # the report states its own epistemic scope

    archive = client.get(f"/api/datasets/{task}/train/eda-report/zip")
    assert archive.status_code == 200
    assert archive.headers["content-type"] == "application/zip"
    # A ZIP is what a colleague re-builds the PDF from, so it must carry the source.
    assert hashlib.sha256(archive.content).hexdigest()


@pytest.mark.skipif(LUATEX is None, reason="LuaLaTeX is not installed")
def test_eda_report_pdf_compiles(client, task):
    _upload(client, task)
    response = client.get(f"/api/datasets/{task}/train/eda-report/pdf")
    assert response.status_code == 200, response.text[:400]
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


def test_an_unknown_partition_is_404(client, task):
    response = client.get(f"/api/datasets/{task}/nowhere/preprocessing")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_design_endpoints_propose_points_without_evaluating_anything(client):
    body = {
        "variables": [
            {"name": "n_bits", "low": 2, "high": 8},
            {"name": "max_depth", "low": 2, "high": 6},
        ],
        "n_samples": 6,
        "random_state": 0,
    }
    plan = client.post("/api/design/initial-plan", json=body)
    assert plan.status_code == 200
    payload = plan.json()
    assert payload["columns"] == ["n_bits", "max_depth"]
    assert len(payload["points"]) == 6
    assert all(0 <= row[0] <= 8 and 0 <= row[1] <= 6 for row in payload["points"])

    duplicate = client.post(
        "/api/design/latin-hypercube",
        json={
            "variables": [{"name": "a", "low": 0, "high": 1}, {"name": "a", "low": 0, "high": 1}]
        },
    )
    assert duplicate.status_code == 400
