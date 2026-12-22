"""Multi-dataset (cohort) plaintext EDA: correction helper and schema comparison.

Task 1 of the multi-dataset EDA plan. The fixtures at the top are shared with the later
marginal/joint comparison tests, so the correlated-shift pair stays available as the
falsifier for the joint layer (identical marginals, different covariance).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from api.cohort import bh_adjust, schema_comparison

# --- deterministic fixtures ---------------------------------------------------------


def _base_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A mixed numeric/categorical frame with a binary target."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(5.0, 2.0, n),
            "cat": rng.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2]),
            "y": rng.integers(0, 2, size=n),
        }
    )


def _shifted_numeric(frame: pd.DataFrame, delta: float = 2.0) -> pd.DataFrame:
    shifted = frame.copy()
    shifted["x1"] = shifted["x1"] + delta
    return shifted


def _shifted_categorical(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace part of the label vocabulary with an unseen category."""
    shifted = frame.copy()
    shifted.loc[shifted["cat"] == "c", "cat"] = "unseen"
    return shifted


def _correlated_shift(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two frames with identical marginals but opposite dependence structure.

    The columns come from a sorted target with noise; reversing ``y`` preserves every
    marginal value while flipping the sign of the covariance. Marginal tests must pass
    while the joint layer catches the pair (Task 4).
    """
    rng = np.random.default_rng(11)
    x = np.sort(rng.normal(0.0, 1.0, len(frame)))
    y = x + 0.1 * rng.normal(0.0, 1.0, len(frame))
    left = pd.DataFrame({"a": x, "b": y})
    right = pd.DataFrame({"a": x, "b": y[::-1]})
    return left, right


# --- Task 1: Benjamini-Hochberg / Holm correction ------------------------------------


def test_bh_adjust_matches_hand_computed_example():
    p_values = [0.01, 0.04, 0.03, 0.002]
    adjusted = bh_adjust(p_values, method="bh")
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.008])


def test_bh_adjust_enforces_monotonicity_and_handles_ties():
    # Sorted raw values are 0.02*3/1=0.06, 0.02*3/2=0.03, 0.5*3/3=0.5;
    # the suffix minimum pulls the first tie down to 0.03.
    assert bh_adjust([0.02, 0.02, 0.5], method="bh") == pytest.approx([0.03, 0.03, 0.5])
    p = [0.009, 0.2, 0.011, 0.001]
    q = bh_adjust(p, method="bh")
    pairs = sorted(zip(p, q, strict=True))
    assert all(a <= b + 1e-12 for (_, a), (_, b) in zip(pairs, pairs[1:], strict=False))
    assert all(adjusted >= raw - 1e-12 for raw, adjusted in zip(p, q, strict=True))
    assert all(0.0 <= value <= 1.0 for value in q)


def test_bh_adjust_handles_empty_missing_values_and_other_methods():
    assert bh_adjust([], method="bh") == []
    assert bh_adjust([0.01, None, 0.04], method="bh") == pytest.approx([0.02, None, 0.04])
    assert bh_adjust([0.01, float("nan"), 0.04], method="bh") == pytest.approx(
        [0.02, None, 0.04]
    )
    assert bh_adjust([0.03, 0.01], method="holm") == pytest.approx([0.03, 0.02])
    assert bh_adjust([0.4, 0.1], method="none") == pytest.approx([0.4, 0.1])


def test_bh_adjust_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        bh_adjust([0.01], method="unknown")
    with pytest.raises(ValueError):
        bh_adjust([-0.1], method="bh")
    with pytest.raises(ValueError):
        bh_adjust([1.2], method="bh")
    with pytest.raises(ValueError):
        bh_adjust(["not-a-number"], method="bh")


# --- Task 1: schema comparison --------------------------------------------------------


def test_schema_comparison_reports_overview_columns_and_missingness():
    train = _base_frame()
    test = train.copy()
    test.loc[0, "x1"] = np.nan
    test["extra"] = 1.0

    payload = schema_comparison({"train": train, "test": test}, target="y")

    assert payload["mode"] == "plaintext"
    assert payload["reference"] == "train"
    assert payload["datasets"] == ["train", "test"]

    columns = payload["columns"]
    assert set(columns["common"]) == {"x1", "x2", "cat", "y"}
    assert set(columns["union"]) == {"x1", "x2", "cat", "y", "extra"}
    assert columns["only"] == {"train": [], "test": ["extra"]}

    overview = {row["dataset"]: row for row in payload["overview"]}
    assert overview["train"]["rows"] == 200
    assert overview["train"]["columns"] == 4
    assert overview["test"]["columns"] == 5
    assert overview["train"]["duplicate_rows"] == 0
    assert overview["train"]["schema_hash"] != overview["test"]["schema_hash"]

    missing = {row["column"]: row for row in payload["missingness"]}
    assert missing["x1"]["datasets"] == pytest.approx({"train": 0.0, "test": 1 / 200})
    assert missing["x1"]["max_rate"] == pytest.approx(1 / 200)
    assert missing["x1"]["spread"] == pytest.approx(1 / 200)
    assert missing["x1"]["min_rate"] == pytest.approx(0.0)
    assert missing["x1"]["role"] == "feature"
    assert missing["y"]["role"] == "target"
    assert missing["extra"]["datasets"]["train"] == pytest.approx(1.0)
    assert missing["extra"]["datasets"]["test"] == pytest.approx(0.0)


def test_schema_comparison_flags_type_mismatches_and_counts_duplicates():
    train = _base_frame()
    test = train.copy()
    test["x1"] = test["x1"].astype(str)  # numeric -> text
    duplicated = pd.concat([train, train.iloc[[0]]], ignore_index=True)

    payload = schema_comparison({"train": train, "test": test, "dup": duplicated}, target="y")

    assert payload["column_types"]["x1"] == {"train": "numeric", "test": "text", "dup": "numeric"}
    mismatch = payload["type_mismatches"]
    assert [row["column"] for row in mismatch] == ["x1"]
    assert mismatch[0]["types"] == {"train": "numeric", "test": "text", "dup": "numeric"}
    assert mismatch[0]["reason"] == "kind_mismatch"

    overview = {row["dataset"]: row for row in payload["overview"]}
    assert overview["dup"]["rows"] == 201
    assert overview["dup"]["duplicate_rows"] == 1
    assert overview["dup"]["duplicate_rate"] == pytest.approx(1 / 201)
    assert overview["train"]["schema_hash"] == overview["dup"]["schema_hash"]
    assert overview["train"]["schema_hash"] != overview["test"]["schema_hash"]


def test_schema_comparison_target_composition_and_total_variation():
    train = _base_frame()
    test = train.copy()
    test["y"] = 1
    partial = train.drop(columns=["y"])

    payload = schema_comparison({"train": train, "test": test, "no-target": partial}, target="y")
    target = payload["target"]

    assert target["column"] == "y"
    assert target["present"] == {"train": True, "test": True, "no-target": False}
    train_shares = train["y"].value_counts(normalize=True).to_dict()
    assert target["composition"]["train"]["n"] == 200
    assert target["composition"]["train"]["counts"]["0"] == int((train["y"] == 0).sum())
    assert target["composition"]["train"]["shares"]["0"] == pytest.approx(
        float(train_shares.get(0, 0.0))
    )
    assert target["composition"]["test"]["counts"] == {"1": 200}
    assert target["composition"]["no-target"] is None
    assert target["total_variation"]["train"] == pytest.approx(0.0)
    assert target["total_variation"]["test"] == pytest.approx(float(train_shares.get(0, 0.0)))
    assert target["total_variation"]["no-target"] is None


def test_schema_comparison_numeric_ranges_deciles_and_reference_bracket():
    train = pd.DataFrame(
        {"x": np.arange(11, dtype=float), "y": [0, 1] * 5 + [0], "cat": list("abcdefghijk")}
    )
    test = pd.DataFrame(
        {"x": [-2.0, 0.0, np.nan, 5.0, 10.0, 12.0], "y": [1] * 6, "cat": list("aabbcc")}
    )

    payload = schema_comparison({"train": train, "test": test}, target="y")
    ranges = {row["column"]: row for row in payload["numeric_ranges"]}

    assert "x" in ranges and "y" not in ranges
    train_range = ranges["x"]["datasets"]["train"]
    test_range = ranges["x"]["datasets"]["test"]
    assert train_range["count"] == 11
    assert train_range["min"] == pytest.approx(0.0)
    assert train_range["max"] == pytest.approx(10.0)
    assert len(train_range["deciles"]) == 11
    assert train_range["deciles"][0] == pytest.approx(0.0)
    assert train_range["deciles"][-1] == pytest.approx(10.0)
    assert test_range["count"] == 5  # NaN excluded
    assert test_range["min"] == pytest.approx(-2.0)
    assert test_range["max"] == pytest.approx(12.0)
    assert ranges["x"]["outside_reference_share"]["train"] == pytest.approx(0.0)
    assert ranges["x"]["outside_reference_share"]["test"] == pytest.approx(2 / 5)

    all_nan = pd.DataFrame({"x": [np.nan, np.nan], "y": [0, 1]})
    nan_payload = schema_comparison({"train": train, "empty": all_nan}, target="y")
    empty_range = {
        row["column"]: row for row in nan_payload["numeric_ranges"]
    }["x"]["datasets"]["empty"]
    assert empty_range["count"] == 0
    assert empty_range["min"] is None
    assert empty_range["max"] is None
    assert empty_range["deciles"] is None
    assert empty_range["reason"] == "no_finite_values"


def test_schema_comparison_respects_ignored_columns_and_reference_choice():
    train = _base_frame()
    test = _shifted_numeric(train, delta=10.0)

    payload = schema_comparison(
        {"train": train, "test": test},
        target="y",
        ignored=["x2"],
        reference="test",
    )
    assert payload["reference"] == "test"
    assert payload["ignored_columns"] == ["x2"]
    roles = {row["column"]: row["role"] for row in payload["missingness"]}
    assert roles["x2"] == "ignored"
    assert payload["target"]["total_variation"]["test"] == pytest.approx(0.0)
    assert payload["target"]["total_variation"]["train"] == pytest.approx(0.0)
    assert "x2" not in {row["column"] for row in payload["numeric_ranges"]}
    assert payload["provenance"]["reference"] == "test"


def test_schema_comparison_rejects_bad_inputs():
    frame = _base_frame(n=10)
    with pytest.raises(ValueError):
        schema_comparison({})
    with pytest.raises(TypeError):
        schema_comparison({"train": [1, 2, 3]})
    with pytest.raises(ValueError):
        schema_comparison({"train": frame.iloc[0:0]})
    with pytest.raises(ValueError):
        schema_comparison({"train": frame}, target="missing")
    with pytest.raises(ValueError):
        schema_comparison({"train": frame}, reference="nope")


def test_schema_comparison_is_deterministic_and_json_safe():
    train = _base_frame()
    test = _shifted_numeric(train)
    first = schema_comparison({"train": train, "test": test}, target="y")
    second = schema_comparison({"train": train, "test": test}, target="y")
    first.pop("provenance")
    second.pop("provenance")
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        second, sort_keys=True, allow_nan=False
    )
