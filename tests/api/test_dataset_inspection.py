"""Dataset inspection endpoints: PII scan, label encoding, encoding preview, duplicates.

All four are plaintext client-side helpers added for the Web UI's Datasets and Data
Preprocessing pages (P1.2/P1.3). They follow the immutable-partition contract: label
encoding materialises a new partition and never rewrites its source.
"""

from __future__ import annotations

import uuid

import pandas as pd
import pytest
from starlette.testclient import TestClient

from api.main import create_app


@pytest.fixture()
def client():
    return TestClient(create_app(mount_runtime=False))


@pytest.fixture()
def task() -> str:
    return f"inspect-{uuid.uuid4().hex[:8]}"


def _upload(
    client,
    task: str,
    frame: pd.DataFrame,
    *,
    name: str = "train",
    target: str | None = None,
):
    data = {"name": name}
    if target:
        data["target"] = target
    return client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": ("rows.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data=data,
    )


def test_sensitive_scan_reports_counts_never_values(client, task):
    frame = pd.DataFrame(
        {
            "email": [f"user{i}@example.com" for i in range(20)],
            "amount": list(range(20)),
            "y": [0, 1] * 10,
        }
    )
    assert _upload(client, task, frame, target="y").status_code == 201
    response = client.get(f"/api/datasets/{task}/train/sensitive-scan")
    assert response.status_code == 200, response.text
    report = response.json()
    assert "email" in report["pii_columns"]
    finding = next(item for item in report["value_findings"] if item["column"] == "email")
    assert finding["pattern_counts"]["email"] > 0
    assert "user0@example.com" not in response.text
    assert report["value_scan"]["rows_scanned"] == 20
    assert report["value_scan"]["truncated"] is False


def test_encode_target_binary_creates_new_partition_with_mapping(client, task):
    frame = pd.DataFrame(
        {
            "x": list(range(12)),
            "label": ["neg"] * 6 + ["pos"] * 6,
        }
    )
    assert _upload(client, task, frame, target="label").status_code == 201

    response = client.post(
        f"/api/datasets/{task}/encode-target",
        json={"partition": "train", "new_partition": "train-encoded", "method": "binary"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["name"] == "train-encoded"
    assert body["transform"]["method"] == "binary"
    assert body["transform"]["mapping"] == {"neg": 0, "pos": 1}
    assert body["transform"]["classes"] == 2

    source = client.get(f"/api/datasets/{task}/train/preview", params={"limit": 2}).json()
    encoded = client.get(f"/api/datasets/{task}/train-encoded/preview", params={"limit": 2}).json()
    # The source keeps its text labels; the new partition carries integers.
    assert isinstance(source["preview"][0]["label"], str)
    assert encoded["preview"][0]["label"] in (0, 1)
    assert encoded["dtypes"]["label"].startswith("int")


def test_encode_target_refuses_binary_for_more_than_two_classes(client, task):
    frame = pd.DataFrame({"x": list(range(9)), "label": list("abc") * 3})
    assert _upload(client, task, frame, target="label").status_code == 201
    response = client.post(
        f"/api/datasets/{task}/encode-target",
        json={"partition": "train", "new_partition": "bad", "method": "binary"},
    )
    assert response.status_code == 422
    assert response.json()["detail"].find("two labels") >= 0

    ordinal = client.post(
        f"/api/datasets/{task}/encode-target",
        json={"partition": "train", "new_partition": "ordinal", "method": "ordinal"},
    )
    assert ordinal.status_code == 201
    assert ordinal.json()["transform"]["mapping"] == {"a": 0, "b": 1, "c": 2}


def test_encode_target_requires_a_configured_target(client, task):
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": ["a", "b", "a", "b"]})
    # Upload without a target so the task config has none.
    assert _upload(client, task, frame).status_code == 201
    response = client.post(
        f"/api/datasets/{task}/encode-target",
        json={"partition": "train", "new_partition": "enc", "method": "ordinal"},
    )
    assert response.status_code == 422
    assert response.headers.get("X-Reason") == "no-target"


def test_encoding_preview_reports_one_hot_width(client, task):
    frame = pd.DataFrame(
        {
            "x": [float(i) for i in range(24)],
            "city": list("abcd") * 6,
            "y": [0, 1] * 12,
        }
    )
    assert _upload(client, task, frame, target="y").status_code == 201
    response = client.get(f"/api/datasets/{task}/train/encoding-preview")
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["input_feature_count"] == 2
    assert preview["output_feature_count"] >= 5  # x + 4 one-hot columns
    city = next(entry for entry in preview["per_column"] if entry["column"] == "city")
    assert city["kind"] == "categorical"
    assert city["output_feature_count"] == 4


def test_duplicate_analysis_reports_feature_duplicates(client, task):
    base = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [4.0, 5.0, 6.0], "y": [0, 1, 0]})
    frame = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    assert _upload(client, task, frame, target="y").status_code == 201
    response = client.get(f"/api/datasets/{task}/train/duplicates")
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["rows_before"] == 4
    # Both members of the duplicate pair are counted; only one row is removable.
    assert report["full_duplicate_rows"] == 2
    assert report["removable_rows"] == 1


def test_transforms_require_a_target_reason(client, task):
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]})
    assert _upload(client, task, frame).status_code == 201
    for path in ("encoding-preview", "duplicates"):
        response = client.get(f"/api/datasets/{task}/train/{path}")
        assert response.status_code == 422, (path, response.text)
        assert response.headers.get("X-Reason") == "no-target"
