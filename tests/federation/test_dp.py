"""F3.1: analytic Gaussian mechanism, calibration, clipping and DP provenance labels."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from hesurrogate.federation import (
    DpError,
    achieved_epsilon,
    calibrate_gaussian,
    clip_parameters,
    dp_label,
    gaussian_delta,
    privatise_average,
    report_guarantee,
)


def test_gaussian_delta_decreases_with_sigma_and_epsilon_and_stays_in_range():
    small = gaussian_delta(1.0, 1.0, 1.0)
    large = gaussian_delta(1.0, 5.0, 1.0)
    assert 0.0 <= large < small <= 1.0
    assert gaussian_delta(2.0, 3.0, 1.0) < gaussian_delta(1.0, 3.0, 1.0)
    assert gaussian_delta(1.0, 100.0, 1.0) < 1e-20
    with pytest.raises(DpError, match="epsilon"):
        gaussian_delta(0.0, 1.0, 1.0)
    with pytest.raises(DpError, match="sigma"):
        gaussian_delta(1.0, -1.0, 1.0)
    with pytest.raises(DpError, match="sensitivity"):
        gaussian_delta(1.0, 1.0, 0.0)


def test_calibrate_gaussian_meets_the_budget_minimally_and_inverts():
    epsilon, delta, sensitivity = 1.0, 1e-5, 1.0
    sigma = calibrate_gaussian(epsilon, delta, sensitivity)
    assert sigma > 0 and math.isfinite(sigma)
    assert gaussian_delta(epsilon, sigma, sensitivity) <= delta * (1 + 1e-9)
    # Minimality: a hair less noise violates the budget.
    assert gaussian_delta(epsilon, sigma * 0.999, sensitivity) > delta
    # The evaluator inverts back to the requested epsilon.
    achieved = achieved_epsilon(sigma, sensitivity, delta)
    assert abs(achieved - epsilon) < 1e-3
    guarantee = report_guarantee(sigma, sensitivity, delta)
    assert guarantee["accountant"] == "analytic-gaussian"
    assert abs(guarantee["achieved_epsilon"] - epsilon) < 1e-3

    # Monotone: smaller epsilon or smaller delta needs more noise.
    assert calibrate_gaussian(0.5, delta, sensitivity) > sigma
    assert calibrate_gaussian(epsilon, delta * 0.1, sensitivity) > sigma
    assert calibrate_gaussian(2.0, delta, sensitivity) < sigma
    # Sensitivity scales sigma linearly.
    assert calibrate_gaussian(epsilon, delta, 2.0) == pytest.approx(2.0 * sigma, rel=1e-9)


def test_calibration_refuses_invalid_budgets_and_impossible_epsilons():
    for bad_epsilon in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(DpError):
            calibrate_gaussian(bad_epsilon, 1e-5, 1.0)
    for bad_delta in (0.0, -1e-5, 1.0, 2.0, float("nan")):
        with pytest.raises(DpError):
            calibrate_gaussian(1.0, bad_delta, 1.0)
    with pytest.raises(DpError, match="sensitivity"):
        calibrate_gaussian(1.0, 1e-5, 0.0)
    with pytest.raises(DpError, match="cannot be honoured|underflows"):
        calibrate_gaussian(1e30, 1e-5, 1.0)
    with pytest.raises(DpError, match="delta"):
        achieved_epsilon(3.0, 1.0, 1.5)


def test_clip_parameters_jointly_bounds_l2_norm_and_is_order_independent():
    arrays = {"w": np.array([3.0, 4.0]), "b": np.array([0.0])}
    clipped, norm, scale = clip_parameters(arrays, 1.0)
    assert norm == pytest.approx(5.0)
    assert scale == pytest.approx(0.2)
    total = np.sqrt(sum(float(np.sum(part**2)) for part in clipped.values()))
    assert total == pytest.approx(1.0)
    np.testing.assert_allclose(clipped["w"], [0.6, 0.8])
    reordered = {"b": arrays["b"], "w": arrays["w"]}
    _, norm_two, scale_two = clip_parameters(reordered, 1.0)
    assert (norm_two, scale_two) == (norm, scale)
    untouched, norm_three, scale_three = clip_parameters(arrays, 10.0)
    assert scale_three == 1.0 and norm_three == pytest.approx(5.0)
    np.testing.assert_array_equal(untouched["w"], arrays["w"])
    with pytest.raises(DpError):
        clip_parameters(arrays, 0.0)
    with pytest.raises(DpError, match="non-empty"):
        clip_parameters({}, 1.0)


def test_privatise_average_matches_the_closed_form_and_is_seedable():
    parties = [
        {"a": np.array([3.0, 4.0]), "b": np.array([0.5])},
        {"a": np.array([0.3, 0.4]), "b": np.array([0.25])},
    ]
    weights = [0.5, 0.5]
    kwargs = {"epsilon": 1.0, "delta": 1e-5, "clip_norm": 1.0}
    noisy, block = privatise_average(parties, weights, seed=7, **kwargs)
    sigma = calibrate_gaussian(1.0, 1e-5, 1.0)
    assert block["sigma"] == pytest.approx(sigma)
    assert block["sensitivity"] == pytest.approx(1.0)
    assert block["mechanism"] == "gaussian"
    assert block["accountant"] == "analytic-gaussian"
    assert block["n_parties"] == 2
    assert block["clipped_parties"] == 1
    assert block["seed"] == 7
    assert block["check"]["delta_le_requested"] is True
    assert block["check"]["delta"] <= 1e-5 * (1 + 1e-9)
    assert abs(block["check"]["achieved_epsilon"] - 1.0) < 1e-3

    scale = 1.0 / math.sqrt(3.0**2 + 4.0**2 + 0.5**2)
    expected_party = {"a": parties[0]["a"] * scale, "b": parties[0]["b"] * scale}
    expected_w = {
        "a": 0.5 * expected_party["a"] + 0.5 * parties[1]["a"],
        "b": 0.5 * expected_party["b"] + 0.5 * parties[1]["b"],
    }
    rng = np.random.default_rng(7)
    expected = {
        "a": expected_w["a"] + rng.normal(0.0, sigma, size=expected_w["a"].shape),
        "b": expected_w["b"] + rng.normal(0.0, sigma, size=expected_w["b"].shape),
    }
    np.testing.assert_allclose(noisy["a"], expected["a"], atol=1e-12)
    np.testing.assert_allclose(noisy["b"], expected["b"], atol=1e-12)

    again, _ = privatise_average(parties, weights, seed=7, **kwargs)
    np.testing.assert_array_equal(again["a"], noisy["a"])
    other, _ = privatise_average(parties, weights, seed=8, **kwargs)
    assert not np.allclose(other["a"], noisy["a"])

    weighted, block_w = privatise_average(
        parties, [0.25, 0.75], seed=7, **kwargs
    )
    assert block_w["sensitivity"] == pytest.approx(2.0 * 1.0 * 0.75)
    assert block_w["max_weight"] == pytest.approx(0.75)
    assert weighted["a"].shape == (2,)


def test_privatise_average_refusals_and_dtype_preservation():
    parties = [
        {"a": np.array([1.0], dtype=np.float32)},
        {"a": np.array([2.0], dtype=np.float32)},
    ]
    noisy, _ = privatise_average(
        parties, [0.5, 0.5], epsilon=1.0, delta=1e-5, clip_norm=1.0, seed=0
    )
    assert noisy["a"].dtype == np.float32
    with pytest.raises(DpError, match="normalise"):
        privatise_average(parties, [0.5, 0.6], epsilon=1.0, delta=1e-5, clip_norm=1.0)
    with pytest.raises(DpError, match="positive"):
        privatise_average(parties, [-0.5, 1.5], epsilon=1.0, delta=1e-5, clip_norm=1.0)
    with pytest.raises(DpError, match="at least two"):
        privatise_average(parties[:1], [1.0], epsilon=1.0, delta=1e-5, clip_norm=1.0)
    with pytest.raises(DpError, match="same parameter array names"):
        privatise_average(
            [{"a": np.array([1.0])}, {"b": np.array([1.0])}],
            [0.5, 0.5],
            epsilon=1.0,
            delta=1e-5,
            clip_norm=1.0,
        )
    with pytest.raises(DpError, match="either rng or seed"):
        privatise_average(
            parties,
            [0.5, 0.5],
            epsilon=1.0,
            delta=1e-5,
            clip_norm=1.0,
            seed=1,
            rng=np.random.default_rng(1),
        )


def test_dp_label_is_explicit_for_none_and_applied_blocks():
    assert dp_label(None) == "DP: none"
    assert dp_label("none") == "DP: none"
    block = {"mechanism": "gaussian", "epsilon": 1.0, "delta": 1e-5, "sigma": 3.7}
    assert dp_label(block) == "DP: ε=1.0, δ=1e-05"
    assert dp_label({"mechanism": "gaussian"}) == "DP: mechanism=gaussian"


def test_dp_module_import_does_not_pull_the_fhe_backend():
    code = (
        "import sys, hesurrogate.federation.dp; "
        "assert 'concrete' not in sys.modules, 'concrete imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'; print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
