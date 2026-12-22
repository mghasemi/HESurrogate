"""Multi-dataset linkage: key discovery and exact join diagnostics (Task 5)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from api.linkage import discover_keys, exact_join

# --- discover_keys -------------------------------------------------------------------


def test_discover_keys_primary_inclusion_dependency_and_no_false_renamed():
    left = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["a", "b", "c", "d"],
            "value": [10.0, 20.0, 30.0, 40.0],
        }
    )
    right = pd.DataFrame(
        {
            "id": [2, 3, 4, 5],
            "name": ["b", "c", "X", "e"],
            "extra": [5, 6, 7, 8],
        }
    )

    payload = discover_keys(left, right)
    assert json.dumps(payload, allow_nan=False)
    assert payload["mode"] == "plaintext"
    assert payload["left_rows"] == 4
    assert payload["right_rows"] == 4
    assert payload["columns"]["common"] == ["id", "name"]
    assert payload["columns"]["only_left"] == ["value"]
    assert payload["columns"]["only_right"] == ["extra"]

    left_keys = {row["column"]: row for row in payload["primary_keys"]["left"]}
    assert left_keys["id"]["exact_key"] is True
    assert left_keys["id"]["candidate"] is True
    assert left_keys["id"]["null_count"] == 0
    assert left_keys["id"]["n_unique"] == 4
    assert left_keys["id"]["uniqueness_rate"] == pytest.approx(1.0)
    assert left_keys["id"]["max_rows_per_key"] == 1

    dependencies = payload["inclusion_dependencies"]
    forward = next(
        entry
        for entry in dependencies
        if entry["child_side"] == "right"
        and entry["child_column"] == "id"
        and entry["parent_side"] == "left"
        and entry["parent_column"] == "id"
    )
    assert forward["matched_rows"] == 3
    assert forward["coverage"] == pytest.approx(0.75)
    assert forward["orphan_rows"] == 1
    assert forward["orphan_rate"] == pytest.approx(0.25)
    assert forward["overlap_distinct"] == 3
    assert forward["n_distinct_child"] == 4
    assert forward["n_distinct_parent"] == 4
    assert forward["jaccard"] == pytest.approx(3 / 5)
    assert forward["cardinality"] == "1:1"
    assert forward["child_exact_key"] is True
    assert forward["parent_exact_key"] is True
    assert forward["child_null_count"] == 0

    assert payload["renamed_columns"] == []
    assert payload["composite_keys"]["left"] == []


def test_discover_keys_proposes_renamed_columns_by_name_and_by_values():
    left = pd.DataFrame({"user_id": [101, 102, 103], "score": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"userId": [102, 103, 104], "flag": [0, 1, 0]})

    payload = discover_keys(left, right)
    proposal = next(
        item
        for item in payload["renamed_columns"]
        if item["left_column"] == "user_id" and item["right_column"] == "userId"
    )
    assert proposal["name_similarity"] == pytest.approx(1.0)
    assert proposal["value_overlap"] == pytest.approx(2 / 3)
    assert proposal["jaccard"] == pytest.approx(2 / 4)
    assert proposal["reason"] == "similar_name"

    dependency = next(
        entry
        for entry in payload["inclusion_dependencies"]
        if entry["child_side"] == "right"
        and entry["child_column"] == "userId"
        and entry["parent_side"] == "left"
        and entry["parent_column"] == "user_id"
    )
    assert dependency["coverage"] == pytest.approx(2 / 3)
    assert dependency["orphan_rows"] == 1
    assert dependency["cardinality"] == "1:1"

    value_left = pd.DataFrame({"uid": [1, 2, 3]})
    value_right = pd.DataFrame({"customer_number": [1, 2, 3]})
    value_payload = discover_keys(value_left, value_right)
    value_proposal = value_payload["renamed_columns"][0]
    assert value_proposal["left_column"] == "uid"
    assert value_proposal["right_column"] == "customer_number"
    assert value_proposal["value_overlap"] == pytest.approx(1.0)
    assert value_proposal["name_similarity"] < 0.6
    assert value_proposal["reason"] == "value_overlap"


def test_discover_keys_finds_composite_keys_and_joins_on_them():
    left = pd.DataFrame(
        {
            "region": ["N", "N", "S", "S"],
            "code": [1, 2, 1, 2],
            "value": [10, 10, 20, 20],
        }
    )
    right = pd.DataFrame(
        {
            "region": ["N", "S", "S"],
            "code": [1, 1, 2],
            "weight": [1.0, 2.0, 3.0],
        }
    )

    discovery = discover_keys(left, right)
    composites = discovery["composite_keys"]["left"]
    assert any(
        set(entry["columns"]) == {"region", "code"} and entry["exact_key"] is True
        for entry in composites
    )
    left_keys = {row["column"]: row for row in discovery["primary_keys"]["left"]}
    assert left_keys["region"]["exact_key"] is False
    assert left_keys["code"]["exact_key"] is False

    joined = exact_join(left, right, ["region", "code"], ["region", "code"])
    assert joined["left_key"] == ["region", "code"]
    assert joined["right_key"] == ["region", "code"]
    assert joined["joined_rows"] == 3
    assert joined["left"]["matched_rows"] == 3
    assert joined["left"]["unmatched_rows"] == 1
    assert joined["left"]["orphan_rows"] == 1
    assert joined["right"]["matched_rows"] == 3
    assert joined["right"]["unmatched_rows"] == 0
    assert joined["cardinality"] == "1:1"


def test_discover_keys_and_join_report_disjoint_keys_as_orphans():
    left = pd.DataFrame({"id": [1, 2, 3], "value": [10.0, 20.0, 30.0]})
    right = pd.DataFrame({"id": [4, 5, 6], "weight": [1.0, 2.0, 3.0]})

    discovery = discover_keys(left, right)
    dependency = next(
        entry
        for entry in discovery["inclusion_dependencies"]
        if entry["child_side"] == "right"
        and entry["child_column"] == "id"
        and entry["parent_side"] == "left"
        and entry["parent_column"] == "id"
    )
    assert dependency["coverage"] == pytest.approx(0.0)
    assert dependency["orphan_rows"] == 3
    assert dependency["orphan_rate"] == pytest.approx(1.0)
    assert dependency["overlap_distinct"] == 0
    assert dependency["jaccard"] == pytest.approx(0.0)
    assert dependency["cardinality"] == "1:1"

    joined = exact_join(left, right, "id", "id")
    assert joined["joined_rows"] == 0
    assert joined["left"]["matched_rows"] == 0
    assert joined["left"]["unmatched_rows"] == 3
    assert joined["left"]["matched_rate"] == pytest.approx(0.0)
    assert joined["right"]["orphan_rows"] == 3
    assert joined["conflict_matrix"] == []
    assert joined["cardinality"] == "1:1"


# --- exact_join ----------------------------------------------------------------------


def test_exact_join_reports_one_to_many_fan_out():
    left = pd.DataFrame({"id": [1, 2], "tag": ["a", "b"]})
    right = pd.DataFrame({"id": [1, 1, 2], "note": ["x", "y", "z"]})

    payload = exact_join(left, right, "id", "id")
    assert payload["joined_rows"] == 3
    assert payload["left"]["matched_rows"] == 2
    assert payload["right"]["matched_rows"] == 3
    assert payload["right"]["duplicate_key_rows"] == 1
    assert payload["right"]["keys_with_multiple_rows"] == 1
    assert payload["right"]["key_unique"] is False
    assert payload["cardinality"] == "1:N"
    assert payload["fan_out"]["max_right_rows_per_left_row"] == 2
    assert payload["fan_out"]["max_left_rows_per_right_row"] == 1
    assert payload["fan_out"]["mean_right_rows_per_left_row"] == pytest.approx(1.5)
    assert payload["fan_out"]["one_to_one"] is False


def test_exact_join_excludes_null_keys_and_counts_them():
    left = pd.DataFrame({"id": [1, None, 3], "v": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"id": [1, 3], "v": [1.0, 3.0]})

    payload = exact_join(left, right, "id", "id")
    assert payload["joined_rows"] == 2
    assert payload["left"]["matched_rows"] == 2
    assert payload["left"]["unmatched_rows"] == 1
    assert payload["left"]["orphan_rows"] == 1
    assert payload["left"]["null_key_rows"] == 1
    assert payload["left"]["non_null_key_rows"] == 2
    assert payload["right"]["null_key_rows"] == 0


def test_exact_join_reports_conflicts_selection_bias_and_leakage():
    left = pd.DataFrame(
        {
            "id": list(range(100)),
            "status": ["a"] * 100,
            "x": np.arange(100, dtype=float),
            "target": [i % 2 for i in range(100)],
        }
    )
    right = pd.DataFrame(
        {
            "id": list(range(60)),
            "status": ["a"] * 40 + ["b"] * 20,
            "y": np.arange(60, dtype=float),
        }
    )

    payload = exact_join(
        left,
        right,
        "id",
        "id",
        target="target",
        selection_bias_bootstrap=60,
        max_examples=3,
    )
    assert json.dumps(payload, allow_nan=False)
    assert payload["joined_rows"] == 60
    assert payload["left"]["matched_rows"] == 60
    assert payload["left"]["unmatched_rows"] == 40
    assert payload["left"]["matched_rate"] == pytest.approx(0.6)
    assert payload["right"]["matched_rows"] == 60
    assert payload["right"]["unmatched_rows"] == 0

    matrix = {row["column"]: row for row in payload["conflict_matrix"]}
    assert "status" in matrix
    status = matrix["status"]
    assert status["comparable_rows"] == 60
    assert status["agree_rows"] == 40
    assert status["conflict_rows"] == 20
    assert status["agree_rate"] == pytest.approx(40 / 60)
    assert len(status["examples"]) == 3
    assert status["examples"][0]["left_key"] == {"id": 40}
    assert status["examples"][0]["right_key"] == {"id": 40}
    assert status["examples"][0]["left_value"] == "a"
    assert status["examples"][0]["right_value"] == "b"

    bias = payload["selection_bias"]
    assert bias["left"]["reason"] is None
    assert bias["left"]["matched_rows"] == 60
    assert bias["left"]["unmatched_rows"] == 40
    assert "x" in bias["left"]["flagged_features"]
    assert bias["right"]["reason"] == "no_unmatched_rows"

    leakage = payload["leakage"]
    assert leakage["flagged"] is True
    join_keys = {(entry["side"], entry["column"]) for entry in leakage["join_keys"]}
    assert {("left", "id"), ("right", "id")} <= join_keys
    flagged = {
        (entry["side"], entry["column"], entry["reason"])
        for entry in leakage["flagged_columns"]
    }
    assert ("left", "target", "target_column") in flagged


# --- validation and filters ----------------------------------------------------------


def test_linkage_validation_and_columns_filter():
    left = pd.DataFrame({"id": [1, 2], "v": [1.0, 2.0]})
    right = pd.DataFrame({"id": [1, 2], "v": [1.0, 2.0]})

    with pytest.raises(TypeError):
        discover_keys([1], right)
    with pytest.raises(ValueError):
        discover_keys(left.iloc[0:0], right)
    with pytest.raises(ValueError):
        discover_keys(left, right, columns=["missing"])
    with pytest.raises(ValueError):
        exact_join(left, right, "missing", "id")
    with pytest.raises(ValueError):
        exact_join(left, right, ["id", "v"], "id")
    with pytest.raises(ValueError):
        exact_join(left.iloc[0:0], right, "id", "id")

    filtered = discover_keys(left, right, columns=["id"])
    assert [row["column"] for row in filtered["primary_keys"]["left"]] == ["id"]
    assert all(
        entry["child_column"] == "id" and entry["parent_column"] == "id"
        for entry in filtered["inclusion_dependencies"]
    )
