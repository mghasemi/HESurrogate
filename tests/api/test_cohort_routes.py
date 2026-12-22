"""Cohort EDA and linkage routes: payload shapes, validation and ACL wiring."""

from __future__ import annotations

import ast
import json
import pathlib
import uuid

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from api import acl, auth
from api.config import settings
from api.main import create_app


def _frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(5.0, 2.0, n),
            "cat": rng.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2]),
            "y": rng.integers(0, 2, size=n),
        }
    )


def _linkage_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    parent = pd.DataFrame(
        {
            "id": list(range(20)),
            "status": ["a"] * 20,
            "x": np.arange(20, dtype=float),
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
    return f"cohort-{uuid.uuid4().hex[:8]}"


def _upload(
    client,
    task: str,
    name: str,
    frame: pd.DataFrame,
    *,
    target: str | None = "y",
    headers: dict[str, str] | None = None,
):
    response = client.post(
        f"/api/datasets/{task}/partitions",
        files={
            "file": (
                f"{name}.csv",
                frame.to_csv(index=False).encode(),
                "text/csv",
            )
        },
        data={"name": name, **({"target": target} if target is not None else {})},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


# --- compare route -------------------------------------------------------------------


def test_compare_route_returns_schema_marginal_and_optional_joint_support(client, task):
    train = _frame()
    shifted = train.copy()
    shifted["x1"] = shifted["x1"] + 2.0
    _upload(client, task, "train", train)
    _upload(client, task, "shifted", shifted)

    response = client.post(
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "shifted"], "seed": 0},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert json.dumps(body, allow_nan=False)
    assert body["mode"] == "plaintext"
    assert body["task_name"] == task
    assert body["datasets"] == ["train", "shifted"]
    assert body["reference"] == "train"
    assert body["target"] == "y"
    assert [entry["dataset"] for entry in body["overview"]] == ["train", "shifted"]
    assert body["schema"]["target"]["column"] == "y"
    assert body["schema"]["target"]["total_variation"]["shifted"] == pytest.approx(0.0)

    marginal = body["marginal"]
    assert marginal["correction"] == "bh"
    assert marginal["alpha"] == pytest.approx(0.05)
    assert marginal["family_size"] == 3
    assert marginal["omnibus_family_size"] == 3
    assert {row["column"] for row in marginal["omnibus"]} == {"cat", "x1", "x2"}
    assert len(marginal["pairwise"]["pairs"]) == 1
    pair = marginal["pairwise"]["pairs"][0]
    assert (pair["reference"], pair["current"]) == ("train", "shifted")
    shifted_row = next(row for row in pair["features"] if row["column"] == "x1")
    assert shifted_row["flagged"] is True
    assert marginal["flags"]
    assert "joint" not in body and "support" not in body
    assert body["provenance"]["mode"] == "plaintext"
    assert body["provenance"]["marginal"]["seed"] == 0

    enriched = client.post(
        f"/api/datasets/{task}/compare",
        json={
            "datasets": ["train", "shifted"],
            "seed": 0,
            "include_joint": True,
            "include_support": True,
            "n_permutations": 30,
        },
    )
    assert enriched.status_code == 200, enriched.text
    enriched_body = enriched.json()
    assert enriched_body["joint"]["distance"][0]["energy"]["raw_p"] < 0.1
    assert enriched_body["joint"]["permanova"]["raw_p"] < 0.1
    assert len(enriched_body["support"]["support"]) == 2


def test_compare_route_resolves_task_target_and_reference_override(client, task):
    train = _frame(seed=1)
    other = _frame(seed=2)
    _upload(client, task, "train", train, target=None)
    _upload(client, task, "other", other, target=None)
    set_target = client.put(f"/api/datasets/{task}/target", json={"target": "y"})
    assert set_target.status_code == 200

    response = client.post(
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "other"], "reference": "other", "seed": 0},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["target"] == "y"
    assert body["reference"] == "other"
    pair = body["marginal"]["pairwise"]["pairs"][0]
    assert (pair["reference"], pair["current"]) == ("other", "train")


def test_compare_route_validation_errors(client, task):
    train = _frame()
    _upload(client, task, "train", train)
    _upload(client, task, "other", train.copy())

    single = client.post(f"/api/datasets/{task}/compare", json={"datasets": ["train"]})
    assert single.status_code == 422
    assert single.headers.get("X-Reason") == "need-multiple-datasets"

    duplicate = client.post(
        f"/api/datasets/{task}/compare", json={"datasets": ["train", "train"]}
    )
    assert duplicate.status_code == 422
    assert duplicate.headers.get("X-Reason") == "duplicate-datasets"

    unknown = client.post(
        f"/api/datasets/{task}/compare", json={"datasets": ["train", "nope"]}
    )
    assert unknown.status_code == 404

    bad_alpha = client.post(
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "other"], "alpha": 1.5},
    )
    assert bad_alpha.status_code == 422
    bad_correction = client.post(
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "other"], "correction": "bogus"},
    )
    assert bad_correction.status_code == 422
    bad_target = client.post(
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "other"], "target": "missing"},
    )
    assert bad_target.status_code == 422
    assert bad_target.headers.get("X-Reason") == "unknown-target"
    bad_reference = client.post(
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "other"], "reference": "nope"},
    )
    assert bad_reference.status_code == 422
    assert bad_reference.headers.get("X-Reason") == "compare-refused"


def test_compare_route_requires_a_target(client):
    task = f"cohort-{uuid.uuid4().hex[:8]}"
    frame = _frame()
    _upload(client, task, "train", frame, target=None)
    _upload(client, task, "test", frame.copy(), target=None)
    response = client.post(
        f"/api/datasets/{task}/compare", json={"datasets": ["train", "test"]}
    )
    assert response.status_code == 422
    assert response.headers.get("X-Reason") == "no-target"


# --- linkage route -------------------------------------------------------------------


def test_linkage_route_discover_and_exact_join(client, task):
    parent, child = _linkage_frames()
    _upload(client, task, "parent", parent, target=None)
    _upload(client, task, "child", child, target=None)

    discovered = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "child", "mode": "discover"},
    )
    assert discovered.status_code == 200, discovered.text
    body = discovered.json()
    assert json.dumps(body, allow_nan=False)
    assert body["mode"] == "plaintext"
    assert body["analysis"] == "discover"
    assert body["left"] == "parent"
    assert body["right"] == "child"
    assert body["join"] is None
    keys = body["keys"]
    left_keys = {row["column"]: row for row in keys["primary_keys"]["left"]}
    assert left_keys["id"]["exact_key"] is True
    dependency = next(
        entry
        for entry in keys["inclusion_dependencies"]
        if entry["child_side"] == "right"
        and entry["child_column"] == "id"
        and entry["parent_side"] == "left"
        and entry["parent_column"] == "id"
    )
    assert dependency["coverage"] == pytest.approx(1.0)
    assert dependency["jaccard"] == pytest.approx(0.5)
    assert dependency["cardinality"] == "1:1"

    filtered = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "child", "mode": "discover", "columns": ["id"]},
    )
    assert filtered.status_code == 200, filtered.text
    assert [
        row["column"] for row in filtered.json()["keys"]["primary_keys"]["left"]
    ] == ["id"]

    exact = client.post(
        f"/api/datasets/{task}/linkage",
        json={
            "left": "parent",
            "right": "child",
            "mode": "exact",
            "left_key": "id",
            "right_key": "id",
            "max_examples": 2,
            "selection_bias_bootstrap": 30,
        },
    )
    assert exact.status_code == 200, exact.text
    joined_body = exact.json()
    assert joined_body["analysis"] == "exact"
    join = joined_body["join"]
    assert join["joined_rows"] == 10
    assert join["left"]["matched_rows"] == 10
    assert join["left"]["unmatched_rows"] == 10
    assert join["right"]["matched_rows"] == 10
    assert join["right"]["unmatched_rows"] == 0
    status = next(row for row in join["conflict_matrix"] if row["column"] == "status")
    assert status["comparable_rows"] == 10
    assert status["agree_rows"] == 5
    assert status["conflict_rows"] == 5
    assert len(status["examples"]) == 2
    assert status["examples"][0]["left_key"] == {"id": 5}
    assert status["examples"][0]["left_value"] == "a"
    assert status["examples"][0]["right_value"] == "b"
    bias = join["selection_bias"]["left"]
    assert bias["reason"] is None
    assert bias["matched_rows"] == 10
    assert bias["unmatched_rows"] == 10
    assert "x" in bias["flagged_features"]
    assert join["selection_bias"]["right"]["reason"] == "no_unmatched_rows"


def test_linkage_route_validation_errors(client, task):
    parent, child = _linkage_frames()
    _upload(client, task, "parent", parent, target=None)
    _upload(client, task, "child", child, target=None)

    missing_keys = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "child", "mode": "exact"},
    )
    assert missing_keys.status_code == 422
    assert missing_keys.headers.get("X-Reason") == "missing-keys"

    unknown = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "missing", "mode": "discover"},
    )
    assert unknown.status_code == 404

    bad_target = client.post(
        f"/api/datasets/{task}/linkage",
        json={
            "left": "parent",
            "right": "child",
            "mode": "discover",
            "target": "missing",
        },
    )
    assert bad_target.status_code == 422
    assert bad_target.headers.get("X-Reason") == "unknown-target"

    bad_mode = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "child", "mode": "fuzzy"},
    )
    assert bad_mode.status_code == 422

    bad_columns = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "child", "columns": ["nope"]},
    )
    assert bad_columns.status_code == 422
    assert bad_columns.headers.get("X-Reason") == "linkage-refused"


# --- ACL and import hygiene ----------------------------------------------------------


def test_compare_and_linkage_routes_preserve_task_acl(client, task, monkeypatch):
    monkeypatch.setattr(settings, "require_auth", True)
    owner = auth.store().create_user(f"owner-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    viewer = auth.store().create_user(f"viewer-{uuid.uuid4().hex[:6]}", "correct-horse-1")
    owner_key, _ = auth.store().create_api_key(owner["user_id"], "ci")
    viewer_key, _ = auth.store().create_api_key(viewer["user_id"], "ci")

    frame = _frame()
    _upload(client, task, "train", frame, headers={"X-API-Key": owner_key})
    _upload(client, task, "test", frame.copy(), headers={"X-API-Key": owner_key})
    acl.store().set_role(
        acl.TASK, task, viewer["user_id"], "viewer", granted_by=owner["user_id"]
    )

    payload = {"datasets": ["train", "test"], "seed": 0}
    viewer_compare = client.post(
        f"/api/datasets/{task}/compare",
        json=payload,
        headers={"X-API-Key": viewer_key},
    )
    assert viewer_compare.status_code == 403
    owner_compare = client.post(
        f"/api/datasets/{task}/compare",
        json=payload,
        headers={"X-API-Key": owner_key},
    )
    assert owner_compare.status_code == 200, owner_compare.text
    viewer_linkage = client.post(
        f"/api/datasets/{task}/linkage",
        json={"left": "train", "right": "test", "mode": "discover"},
        headers={"X-API-Key": viewer_key},
    )
    assert viewer_linkage.status_code == 403
    unauthenticated = client.post(f"/api/datasets/{task}/compare", json=payload)
    assert unauthenticated.status_code == 401


def test_cohort_routes_and_modules_have_no_module_scope_fhe_import():
    root = pathlib.Path(__file__).resolve().parents[2]
    for relative in ("api/cohort.py", "api/linkage.py", "api/routers/datasets.py"):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(
                name.startswith("concrete") or name.startswith("torch") for name in names
            ), f"{relative} imports an FHE backend at module scope: {names}"
