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

from api.cohort import (
    analyze_support,
    bh_adjust,
    compare_joint,
    compare_many,
    compare_marginal,
    schema_comparison,
)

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


# --- Task 2: marginal comparison -----------------------------------------------------


def test_compare_marginal_numeric_shift_is_detected_with_effect_sizes():
    train = _base_frame()
    test = _shifted_numeric(train, delta=2.0)

    payload = compare_marginal(train, test, target="y", seed=0)
    assert payload["mode"] == "plaintext"
    assert payload["correction"] == "bh"
    assert payload["family_size"] == 3  # x1, x2 numeric; cat categorical; y excluded

    rows = {row["column"]: row for row in payload["features"]}
    assert set(rows) == {"x1", "x2", "cat"}

    shifted = rows["x1"]
    assert shifted["kind"] == "numeric"
    assert shifted["reason"] is None
    assert shifted["n_reference"] == 200
    assert shifted["n_current"] == 200
    assert shifted["ks_statistic"] > 0.5
    assert shifted["raw_p"] < 1e-6
    assert shifted["q_value"] is not None and shifted["q_value"] < payload["alpha"]
    assert shifted["significant"] is True
    assert shifted["psi"] > 0.25
    assert shifted["psi_severity"] == "major"
    assert "psi_major" in shifted["flags"]
    assert shifted["flagged"] is True
    assert shifted["wasserstein_distance"] > 1.0
    assert shifted["wasserstein_normalized"] > 1.0
    assert shifted["cliffs_delta"] > 0.6
    delta_ci = shifted["cliffs_delta_ci"]
    assert delta_ci is not None and delta_ci[0] > 0.0 and delta_ci[0] <= delta_ci[1]
    assert shifted["hodges_lehmann_shift"] == pytest.approx(2.0, abs=1e-9)
    hl_ci = shifted["hodges_lehmann_ci"]
    assert hl_ci is not None and 0.5 < hl_ci[0] <= hl_ci[1] < 3.5

    unchanged = rows["x2"]
    assert unchanged["flagged"] is False
    assert unchanged["flags"] == []
    assert unchanged["significant"] is False
    assert unchanged["psi"] == pytest.approx(0.0, abs=1e-9)
    assert unchanged["raw_p"] == pytest.approx(1.0)
    assert unchanged["cliffs_delta"] == pytest.approx(0.0, abs=1e-9)
    assert unchanged["hodges_lehmann_shift"] == pytest.approx(0.0, abs=1e-9)
    assert rows["cat"]["flagged"] is False


def test_compare_marginal_identical_copies_are_unflagged_deterministic_and_json_safe():
    train = _base_frame()
    copy = train.copy()

    first = compare_marginal(train, copy, target="y", seed=3)
    second = compare_marginal(train, copy, target="y", seed=3)
    assert json.dumps(first, allow_nan=False)
    first_without_time = {key: value for key, value in first.items() if key != "provenance"}
    second_without_time = {key: value for key, value in second.items() if key != "provenance"}
    assert first_without_time == second_without_time

    assert all(row["flagged"] is False for row in first["features"])
    assert all(row["flags"] == [] for row in first["features"])
    assert all(row["significant"] is False for row in first["features"])
    numeric = {row["column"]: row for row in first["features"] if row["kind"] == "numeric"}
    assert numeric["x1"]["psi"] == pytest.approx(0.0, abs=1e-9)
    assert numeric["x1"]["cliffs_delta"] == pytest.approx(0.0, abs=1e-9)
    assert numeric["x1"]["hodges_lehmann_shift"] == pytest.approx(0.0, abs=1e-9)
    categorical = next(row for row in first["features"] if row["kind"] == "categorical")
    assert categorical["total_variation"] == pytest.approx(0.0)
    assert categorical["jensen_shannon"] == pytest.approx(0.0)
    assert categorical["unseen_category_rate"] == pytest.approx(0.0)
    assert categorical["cramers_v"] == pytest.approx(0.0, abs=1e-9)


def test_compare_marginal_categorical_shift_reports_unseen_rate_and_jsd():
    train = _base_frame()
    test = _shifted_categorical(train)

    payload = compare_marginal(train, test, target="y", seed=0)
    row = next(item for item in payload["features"] if item["column"] == "cat")

    assert row["kind"] == "categorical"
    assert row["reason"] is None
    expected_unseen = float((train["cat"] == "c").mean())
    assert row["unseen_category_rate"] == pytest.approx(expected_unseen)
    assert row["total_variation"] == pytest.approx(expected_unseen)
    assert row["jensen_shannon"] > 0.0
    assert row["levels"] == 4
    assert row["p_method"] == "chi_square"
    assert row["cramers_v"] == pytest.approx(np.sqrt(row["chi2"] / 400.0))
    assert row["cramers_v"] > 0.3
    assert row["cramers_v_ci"] is not None and row["cramers_v_ci"][0] > 0.0
    assert row["total_variation_ci"] is not None
    assert "cramers_v_medium" in row["flags"]
    assert "total_variation_small" in row["flags"]
    assert row["flagged"] is True
    assert row["raw_p"] < 0.05
    assert row["significant"] is True


def test_compare_marginal_categorical_guard_uses_monte_carlo_and_handles_many_levels():
    left = pd.DataFrame({"cat": ["a"] * 97 + ["b"] * 3})
    right = pd.DataFrame({"cat": ["a"] * 199 + ["b"] * 1})

    payload = compare_marginal(left, right, seed=0)
    row = payload["features"][0]
    assert row["p_method"] == "monte_carlo"
    assert row["min_expected"] < 5.0
    assert row["mc_reps"] == payload["provenance"]["mc_reps"]
    assert 0.0 < row["raw_p"] <= 1.0
    assert row["q_value"] == pytest.approx(row["raw_p"])
    again = compare_marginal(left, right, seed=0)
    assert again["features"] == payload["features"]

    many_left = pd.DataFrame({"cat": [f"v{i}" for i in range(60)]})
    many_right = pd.DataFrame({"cat": [f"v{i}" for i in range(59, -1, -1)]})
    many = compare_marginal(many_left, many_right, seed=0)
    many_row = many["features"][0]
    assert many_row["reason"] == "too_many_levels"
    assert many_row["raw_p"] is None
    assert many_row["q_value"] is None
    assert many_row["flagged"] is False
    assert many["family_size"] == 0
    assert many_row["total_variation"] == pytest.approx(0.0)


def test_compare_marginal_reports_untestable_columns_without_counting_them():
    n = 20
    reference = pd.DataFrame(
        {
            "tiny": [1.0, 2.0, 3.0, 4.0, 5.0] + [np.nan] * 15,
            "mixed": np.arange(n, dtype=float),
        }
    )
    current = pd.DataFrame(
        {
            "tiny": [1.0, 2.0, 3.0, 4.0, 5.0] + [np.nan] * 15,
            "mixed": [f"v{i}" for i in range(n)],
        }
    )

    payload = compare_marginal(
        reference, current, features=["tiny", "mixed", "absent"], seed=0
    )
    rows = {row["column"]: row for row in payload["features"]}
    assert rows["tiny"]["reason"] == "too_few_finite_values"
    assert rows["tiny"]["raw_p"] is None and rows["tiny"]["flagged"] is False
    assert rows["mixed"]["reason"] == "type_mismatch"
    assert rows["mixed"]["raw_p"] is None
    assert rows["absent"]["reason"] == "missing_column"
    assert payload["family_size"] == 0
    assert [row["column"] for row in payload["features"]] == ["absent", "mixed", "tiny"]

    capped = compare_marginal(_base_frame(), _base_frame(), max_columns=2, seed=0)
    assert len(capped["features"]) == 2
    assert capped["provenance"]["features_truncated"] is True


def test_compare_marginal_rejects_bad_inputs():
    frame = _base_frame(n=20)
    with pytest.raises(TypeError):
        compare_marginal([1, 2], frame)
    with pytest.raises(TypeError):
        compare_marginal(frame, {"not": "a frame"})
    with pytest.raises(ValueError):
        compare_marginal(frame.iloc[0:0], frame)
    with pytest.raises(ValueError):
        compare_marginal(frame, frame, alpha=1.5)
    with pytest.raises(ValueError):
        compare_marginal(frame, frame, correction="bogus")
    with pytest.raises(ValueError):
        compare_marginal(frame, frame, max_rows=-1)


# --- Task 3: omnibus tests and the K x K pairwise matrix -----------------------------


def test_compare_many_omnibus_matrix_and_reference_choice():
    train = _base_frame(n=150, seed=1)
    drifted = _shifted_numeric(train, delta=1.5)
    categorical_shift = _shifted_categorical(train)
    frames = {"a": train, "b": drifted, "c": categorical_shift}

    payload = compare_many(frames, target="y", reference="b", seed=0)
    assert json.dumps(payload, allow_nan=False)
    assert payload["datasets"] == ["a", "b", "c"]
    assert payload["reference"] == "b"
    assert payload["correction"] == "bh"
    assert payload["family_size"] == 9  # 3 features x 3 pairs
    assert payload["pairwise"]["family_size"] == 9
    assert payload["omnibus_family_size"] == 3

    pairs = {
        (entry["reference"], entry["current"]): entry
        for entry in payload["pairwise"]["pairs"]
    }
    assert set(pairs) == {("b", "a"), ("a", "c"), ("b", "c")}
    pair_rows = {
        key: {row["column"]: row for row in entry["features"]} for key, entry in pairs.items()
    }
    assert pair_rows[("b", "a")]["x1"]["flagged"] is True
    assert pair_rows[("b", "a")]["cat"]["flagged"] is False
    assert pair_rows[("a", "c")]["x1"]["flagged"] is False
    assert pair_rows[("a", "c")]["cat"]["flagged"] is True
    assert pair_rows[("b", "c")]["x1"]["flagged"] is True
    assert pair_rows[("b", "c")]["cat"]["flagged"] is True

    omnibus = {row["column"]: row for row in payload["omnibus"]}
    assert set(omnibus) == {"cat", "x1", "x2"}
    assert omnibus["x1"]["test"] == "kruskal_wallis"
    assert omnibus["x1"]["kind"] == "numeric"
    assert omnibus["x1"]["n_datasets"] == 3
    assert omnibus["x1"]["raw_p"] < 0.01
    assert omnibus["x1"]["significant"] is True
    assert omnibus["x1"]["effect_measure"] == "epsilon_squared"
    assert omnibus["x1"]["effect"] > 0.0
    assert set(omnibus["x1"]["per_dataset"]) == {"a", "b", "c"}

    assert omnibus["cat"]["test"] == "chi_square"
    assert omnibus["cat"]["kind"] == "categorical"
    assert omnibus["cat"]["df"] == 6  # 3 datasets x 4 union levels
    assert omnibus["cat"]["raw_p"] < 0.01
    assert omnibus["cat"]["significant"] is True
    assert omnibus["cat"]["effect_measure"] == "cramers_v"
    assert omnibus["cat"]["effect"] > 0.1

    assert omnibus["x2"]["raw_p"] > 0.05
    assert omnibus["x2"]["significant"] is False

    matrix = {
        (row["dataset"], cell["dataset"]): cell
        for row in payload["pairwise"]["matrix"]
        for cell in row["cells"]
    }
    assert len(payload["pairwise"]["matrix"]) == 3
    for name in ("a", "b", "c"):
        assert matrix[(name, name)]["self"] is True
        assert matrix[(name, name)]["flagged_features"] == 0
    assert matrix[("a", "b")]["flagged_features"] == 1
    assert matrix[("a", "c")]["flagged_features"] == 1
    assert matrix[("b", "c")]["flagged_features"] == 2
    for left in ("a", "b", "c"):
        for right in ("a", "b", "c"):
            assert (
                matrix[(left, right)]["flagged_features"]
                == matrix[(right, left)]["flagged_features"]
            )
            assert (
                matrix[(left, right)]["significant_features"]
                == matrix[(right, left)]["significant_features"]
            )

    consolidated = {row["column"]: row for row in payload["features"]}
    assert consolidated["x1"]["flagged"] is True
    assert consolidated["x1"]["flagged_pairs"] == 2
    assert consolidated["x1"]["max_effect_measure"] == "abs_cliffs_delta"
    assert consolidated["x1"]["max_effect"] > 0.5
    assert consolidated["x1"]["max_effect_pair"] in (["b", "a"], ["b", "c"])
    assert consolidated["x1"]["omnibus_significant"] is True
    assert consolidated["cat"]["flagged"] is True
    assert consolidated["cat"]["flagged_pairs"] == 2
    assert consolidated["cat"]["max_effect_measure"] in {"total_variation", "cramers_v"}
    assert consolidated["x2"]["flagged"] is False
    assert consolidated["x2"]["omnibus_significant"] is False
    assert len(payload["flags"]) == 4
    for entry in payload["pairwise"]["pairs"]:
        for row in entry["features"]:
            if row["raw_p"] is not None:
                assert row["q_value"] is not None
                assert row["q_value"] >= row["raw_p"] - 1e-12


def test_compare_many_k2_matches_direct_compare_marginal():
    train = _base_frame()
    test = _shifted_numeric(train, delta=2.0)

    many = compare_many({"train": train, "test": test}, target="y", seed=0)
    direct = compare_marginal(train, test, target="y", seed=0)
    entry = many["pairwise"]["pairs"][0]
    assert entry["reference"] == "train"
    assert entry["current"] == "test"
    assert many["family_size"] == direct["family_size"]
    assert many["pairwise"]["family_size"] == direct["family_size"]
    assert entry["features"] == direct["features"]

    swapped = compare_many({"train": train, "test": test}, target="y", reference="test", seed=0)
    swapped_entry = swapped["pairwise"]["pairs"][0]
    assert (swapped_entry["reference"], swapped_entry["current"]) == ("test", "train")
    direct_swapped = compare_marginal(test, train, target="y", seed=0)
    assert swapped_entry["features"] == direct_swapped["features"]


def test_compare_many_identical_datasets_yield_no_flags():
    base = _base_frame()
    frames = {"a": base.copy(), "b": base.copy(), "c": base.copy()}

    payload = compare_many(frames, target="y", seed=0)
    assert payload["family_size"] == 9
    assert payload["flags"] == []
    assert all(row["flagged"] is False for row in payload["features"])
    assert all(row["significant"] is False for row in payload["omnibus"])
    for entry in payload["pairwise"]["pairs"]:
        assert all(row["flagged"] is False for row in entry["features"])
        assert all(row["significant"] is False for row in entry["features"])
    for row in payload["pairwise"]["matrix"]:
        assert all(cell["flagged_features"] == 0 for cell in row["cells"])


def test_compare_many_omnibus_monte_carlo_three_groups():
    frames = {
        "a": pd.DataFrame({"cat": ["x"] * 19 + ["y"]}),
        "b": pd.DataFrame({"cat": ["x"] * 18 + ["y"] * 2}),
        "c": pd.DataFrame({"cat": ["x"] * 20}),
    }
    payload = compare_many(frames, seed=0)
    row = payload["omnibus"][0]
    assert row["test"] == "chi_square"
    assert row["p_method"] == "monte_carlo"
    assert row["df"] == 2  # (3 datasets - 1) x (2 levels - 1)
    assert 0.0 < row["raw_p"] <= 1.0
    assert payload["provenance"]["sampled"] is False
    assert json.dumps(payload, allow_nan=False)

    again = compare_many(frames, seed=0)
    assert again["omnibus"] == payload["omnibus"]
    assert again["pairwise"]["pairs"] == payload["pairwise"]["pairs"]


def test_compare_many_handles_partial_schema_and_rejects_bad_inputs():
    base = _base_frame(n=80)
    partial = base.drop(columns=["x2"]).copy()

    payload = compare_many({"a": base, "b": partial, "c": base.copy()}, target="y", seed=0)
    pairs = {
        (entry["reference"], entry["current"]): entry
        for entry in payload["pairwise"]["pairs"]
    }
    rows_bc = {row["column"]: row for row in pairs[("b", "c")]["features"]}
    assert "x2" not in rows_bc
    omnibus = {row["column"]: row for row in payload["omnibus"]}
    assert omnibus["x2"]["n_datasets"] == 2
    assert omnibus["x2"]["test"] == "kruskal_wallis"
    consolidated = {row["column"]: row for row in payload["features"]}
    assert consolidated["x2"]["pairwise_tested"] == 1  # only the (a, c) pair has it

    with pytest.raises(ValueError):
        compare_many({})
    with pytest.raises(ValueError):
        compare_many({"only": base})
    with pytest.raises(ValueError):
        compare_many({"a": base, "b": base.copy()}, reference="missing")
    with pytest.raises(ValueError):
        compare_many({"a": base, "b": base.copy()}, target="missing")
    with pytest.raises(TypeError):
        compare_many({"a": base, "b": [1, 2]})
    with pytest.raises(ValueError):
        compare_many({"a": base, "b": base.copy()}, correction="bogus")


# --- Task 4: joint structure and support ---------------------------------------------


def test_compare_joint_catches_correlated_shift_marginals_miss():
    base = _base_frame()
    left, right = _correlated_shift(base)

    marginal = compare_marginal(left, right, seed=0)
    assert all(row["flagged"] is False for row in marginal["features"])
    assert all(
        row["raw_p"] is not None and row["raw_p"] > 0.5 for row in marginal["features"]
    )

    joint = compare_joint({"left": left, "right": right}, seed=0, n_permutations=100)
    assert json.dumps(joint, allow_nan=False)
    correlation = joint["correlations"][0]
    assert (correlation["reference"], correlation["current"]) == ("left", "right")
    assert correlation["features"] == ["a", "b"]
    assert correlation["reason"] is None
    assert correlation["frobenius"] > 1.5
    assert correlation["max_abs_difference"] > 1.5
    assert correlation["raw_p"] < 0.05
    assert len(correlation["top_pairs"]) == 1
    top = correlation["top_pairs"][0]
    assert {top["left"], top["right"]} == {"a", "b"}
    assert abs(top["difference"]) > 1.5

    distance = joint["distance"][0]
    assert distance["reason"] is None
    assert distance["energy"]["statistic"] > 0.0
    assert distance["energy"]["raw_p"] < 0.05
    assert distance["mmd"]["statistic"] > 0.0
    assert distance["mmd"]["bandwidth"] > 0.0
    assert distance["mmd"]["raw_p"] < 0.05

    # PERMANOVA is a distance-geometry centroid test and must not claim a pure
    # dependence shift with identical marginals and identical centroids.
    permanova = joint["permanova"]
    assert permanova["reason"] is None
    assert permanova["distance"] == "euclidean_standardized"
    assert permanova["raw_p"] > 0.5

    pca = joint["pca"]
    assert pca["reason"] is None
    assert pca["features"] == ["a", "b"]
    assert len(pca["explained_variance_ratio"]) == 2
    assert sum(pca["explained_variance_ratio"]) == pytest.approx(1.0, abs=1e-6)
    assert set(pca["scores"]) == {"left", "right"}
    assert len(pca["scores"]["left"]) == 200
    assert set(pca["loadings"]) == {"a", "b"}


def test_compare_joint_identical_copies_yield_large_p_values_and_deterministic():
    base = _base_frame(n=100)
    frames = {"a": base.copy(), "b": base.copy()}

    first = compare_joint(frames, target="y", seed=5, n_permutations=80)
    second = compare_joint(frames, target="y", seed=5, n_permutations=80)
    assert json.dumps(first, allow_nan=False)
    first_without_time = {key: value for key, value in first.items() if key != "provenance"}
    second_without_time = {key: value for key, value in second.items() if key != "provenance"}
    assert first_without_time == second_without_time

    correlation = first["correlations"][0]
    assert correlation["frobenius"] == pytest.approx(0.0, abs=1e-12)
    assert correlation["raw_p"] > 0.5
    distance = first["distance"][0]
    assert distance["energy"]["statistic"] == pytest.approx(0.0, abs=1e-9)
    assert distance["energy"]["raw_p"] > 0.5
    assert distance["mmd"]["statistic"] == pytest.approx(0.0, abs=1e-12)
    assert distance["mmd"]["raw_p"] > 0.5
    permanova = first["permanova"]
    assert permanova["reason"] is None
    assert permanova["n_datasets"] == 2
    assert permanova["raw_p"] > 0.5


def test_compare_joint_permanova_detects_location_shift():
    base = _base_frame(n=100, seed=2)
    shifted = _shifted_numeric(base, delta=1.5)
    far = _shifted_numeric(base, delta=3.0)

    payload = compare_joint(
        {"a": base, "b": shifted, "c": far}, target="y", seed=0, n_permutations=60
    )
    permanova = payload["permanova"]
    assert permanova["reason"] is None
    assert permanova["n_datasets"] == 3
    assert permanova["distance"] == "gower"
    assert permanova["statistic"] > 1.0
    assert permanova["raw_p"] < 0.05
    assert permanova["df_between"] == 2
    assert len(payload["correlations"]) == 3
    assert len(payload["distance"]) == 3
    pairs = {
        (entry["reference"], entry["current"]): entry for entry in payload["correlations"]
    }
    assert set(pairs) == {("a", "b"), ("a", "c"), ("b", "c")}

    numeric_frames = {
        "a": base[["x1", "x2"]].copy(),
        "b": shifted[["x1", "x2"]].copy(),
    }
    numeric = compare_joint(numeric_frames, n_permutations=30)
    assert numeric["permanova"]["distance"] == "euclidean_standardized"
    assert numeric["permanova"]["raw_p"] < 0.05


def test_analyze_support_reports_novelty_rates_and_respects_row_cap():
    base = _base_frame(n=120)
    shifted = _shifted_numeric(base, delta=2.0)

    payload = analyze_support({"base": base, "shifted": shifted}, target="y", seed=0)
    assert json.dumps(payload, allow_nan=False)
    entries = {(entry["source"], entry["target"]): entry for entry in payload["support"]}
    assert set(entries) == {("base", "shifted"), ("shifted", "base")}
    forward = entries[("base", "shifted")]
    assert forward["reason"] is None
    assert forward["features"] == ["x1", "x2"]
    assert forward["n_source"] == 120
    assert forward["n_target"] == 120
    assert forward["k"] == 5
    assert forward["outside_rate"] > 0.25
    assert forward["source_nn_p95"] > 0.0
    assert forward["target_to_source_quantiles"]["median"] > forward["source_nn_median"]
    assert forward["target_knn_mean_quantiles"]["median"] > 0.0
    reverse = entries[("shifted", "base")]
    assert reverse["outside_rate"] > 0.25
    assert reverse["target_to_source_quantiles"]["median"] > reverse["source_nn_median"]

    identical_frame = base.head(40)
    identical = analyze_support(
        {"a": identical_frame, "b": identical_frame.copy()}, target="y", seed=0
    )
    entry = next(e for e in identical["support"] if e["source"] == "a")
    assert entry["outside_rate"] == pytest.approx(0.0)
    assert entry["target_to_source_quantiles"]["median"] == pytest.approx(0.0)
    assert entry["sampled"] is False

    capped = analyze_support(
        {"base": base, "copy": base.copy()},
        target="y",
        seed=0,
        max_support_rows=40,
        k=3,
    )
    capped_entry = next(
        e for e in capped["support"] if e["source"] == "base" and e["target"] == "copy"
    )
    assert capped_entry["n_source"] == 40
    assert capped_entry["n_target"] == 40
    assert capped_entry["k"] == 3
    assert capped_entry["sampled"] is True
    assert 0.0 <= capped_entry["outside_rate"] <= 1.0


def test_compare_many_includes_joint_and_support_on_request():
    base = _base_frame(n=80)
    shifted = _shifted_numeric(base, delta=2.0)
    frames = {"a": base, "b": shifted}

    plain = compare_many(frames, target="y", seed=0)
    assert "joint" not in plain and "support" not in plain

    enriched = compare_many(
        frames,
        target="y",
        seed=0,
        include_joint=True,
        include_support=True,
        n_permutations=60,
    )
    joint = enriched["joint"]
    assert joint["correlations"][0]["reason"] is None
    assert joint["distance"][0]["energy"]["raw_p"] < 0.05
    assert joint["permanova"]["raw_p"] < 0.05
    support = enriched["support"]["support"]
    assert len(support) == 2
    assert all(entry["reason"] is None for entry in support)
    assert all(entry["outside_rate"] > 0.2 for entry in support)


def test_compare_joint_and_support_validate_inputs():
    base = _base_frame(n=40)
    with pytest.raises(ValueError):
        compare_joint({"only": base})
    with pytest.raises(ValueError):
        compare_joint({"a": base, "b": base.copy()}, reference="missing")
    with pytest.raises(ValueError):
        compare_joint({"a": base, "b": base.copy()}, n_permutations=0)
    with pytest.raises(ValueError):
        analyze_support({"only": base})
    with pytest.raises(ValueError):
        analyze_support({"a": base, "b": base.copy()}, k=0)
    with pytest.raises(ValueError):
        compare_many({"a": base, "b": base.copy()}, include_joint=True, n_permutations=0)

    categorical_only = {
        "a": pd.DataFrame({"c": list("xyxyxyxyxy")}),
        "b": pd.DataFrame({"c": list("xyxyxyxyxy")}),
    }
    payload = compare_joint(categorical_only, n_permutations=10)
    assert payload["correlations"][0]["reason"] == "insufficient_numeric_features"
    assert payload["distance"][0]["reason"] == "insufficient_numeric_features"
    assert payload["pca"]["reason"] == "insufficient_numeric_features"
