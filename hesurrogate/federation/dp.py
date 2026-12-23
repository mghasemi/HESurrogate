"""Minimal one-shot differential privacy for federated parameter averages (plan F3).

Side of the FHE boundary: **coordinator**, plaintext. Nothing here imports ``concrete`` or
``torch`` and no privacy library is required: the mechanism is the analytic Gaussian
mechanism (Balle & Wang 2018) with the standard normal CDF from SciPy.

What it protects
----------------
A released **averaged parameter vector** with L2 sensitivity ``Δ`` against inference about
an individual party's contribution. Each party's parameter contribution is clipped to L2
norm ``C``; the sensitivity of a weighted mean with normalised weights ``w_i`` is
``Δ = 2 C max_i w_i`` (for a uniform mean ``2C/n``). Independent ``N(0, σ²)`` noise is added
to every released coordinate, with ``σ`` calibrated so the analytic Gaussian delta at
``(ε, σ, Δ)`` is at most the requested ``δ``. This is a one-shot mechanism: no composition
across coordinates (the vector is released under the L2 sensitivity) and no composition
across repeated aggregations.

What it does NOT cover
----------------------
Not per-row local DP, not DP-SGD, not DP trees and not secure aggregation. It does not
protect the local training step or a party's own model; the coordinator still sees every
party's model state in plaintext. See ``docs/federation-design.md`` §F3.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import log_ndtr

__all__ = [
    "DpError",
    "DP_SCHEME_VERSION",
    "gaussian_delta",
    "calibrate_gaussian",
    "achieved_epsilon",
    "report_guarantee",
    "clip_parameters",
    "privatise_average",
    "dp_label",
]

DP_SCHEME_VERSION = "1"

#: Below this ratio a calibrated sigma is numerically indistinguishable from zero (mean
#: epsilon far beyond what float arithmetic can honour); the calibration refuses instead of
#: returning a meaningless noise scale.
_MIN_SIGMA_RATIO = 1e-12


class DpError(ValueError):
    """A refused or invalid differential-privacy request."""


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DpError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise DpError(f"{name} must be finite and positive, got {value!r}")
    return number


def _delta_at(epsilon: float, sigma: float, sensitivity: float) -> float:
    """Analytic Gaussian ``δ`` without range validation (``epsilon >= 0``)."""
    a = sensitivity / (2.0 * sigma)
    b = epsilon * sigma / sensitivity
    log_term1 = float(log_ndtr(a - b))
    log_term2 = float(epsilon + log_ndtr(-a - b))
    if not math.isfinite(log_term1) or log_term1 < -745.0:
        return 0.0
    if log_term2 >= log_term1:
        return 0.0
    factor = 1.0 if log_term2 < -745.0 else 1.0 - math.exp(log_term2 - log_term1)
    delta = math.exp(log_term1) * factor
    return min(max(delta, 0.0), 1.0)


def gaussian_delta(epsilon: float, sigma: float, sensitivity: float) -> float:
    """Analytic Gaussian-mechanism ``δ`` at ``(ε, σ, L2 sensitivity)``.

    Computed with log-space CDF to stay stable in the small-δ regime:
    ``δ = Φ(Δ/(2σ) - εσ/Δ) - e^ε Φ(-Δ/(2σ) - εσ/Δ)``. ``δ`` decreases as ``ε`` grows
    (a larger epsilon is a weaker privacy requirement); a mechanism satisfies ``(ε, δ)``-DP
    when this value is at most the requested ``δ``.
    """
    epsilon = _positive_finite(epsilon, "epsilon")
    sigma = _positive_finite(sigma, "sigma")
    sensitivity = _positive_finite(sensitivity, "sensitivity")
    return _delta_at(epsilon, sigma, sensitivity)


def calibrate_gaussian(epsilon: float, delta: float, sensitivity: float) -> float:
    """Smallest ``σ`` whose analytic Gaussian ``δ(ε, σ, Δ)`` is at most ``delta``.

    Raises:
        DpError: On a non-positive/invalid budget or sensitivity, or when the requested
            budget cannot be honoured in float precision (epsilon so large that sigma would
            underflow below ``1e-12 * sensitivity``).
    """
    epsilon = _positive_finite(epsilon, "epsilon")
    sensitivity = _positive_finite(sensitivity, "sensitivity")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise DpError(f"delta must be a number, got {delta!r}")
    delta_value = float(delta)
    if not math.isfinite(delta_value) or not 0.0 < delta_value < 1.0:
        raise DpError(f"delta must be finite and in (0, 1), got {delta!r}")

    # Classical sigma is a comfortable upper bound; expand if numerical drift says otherwise.
    sigma_high = sensitivity * math.sqrt(2.0 * math.log(1.25 / delta_value)) / epsilon
    sigma_high = max(sigma_high, sensitivity * 1e-9)
    for _ in range(200):
        if gaussian_delta(epsilon, sigma_high, sensitivity) <= delta_value:
            break
        sigma_high *= 2.0
    else:  # pragma: no cover - monotone in sigma, unreachable
        raise DpError(
            f"epsilon={epsilon} cannot be honoured at delta={delta_value} for "
            f"sensitivity={sensitivity}"
        )
    sigma_low = max(sigma_high * 1e-15, 1e-300)
    if gaussian_delta(epsilon, sigma_low, sensitivity) <= delta_value:
        raise DpError(
            f"epsilon={epsilon} cannot be honoured at delta={delta_value}: the required "
            "noise sigma underflows float precision (increase delta or lower epsilon)"
        )
    for _ in range(200):
        middle = math.sqrt(sigma_low * sigma_high)
        if not math.isfinite(middle) or middle <= 0:
            break
        if gaussian_delta(epsilon, middle, sensitivity) <= delta_value:
            sigma_high = middle
        else:
            sigma_low = middle
    sigma = sigma_high
    if not math.isfinite(sigma) or sigma <= 0:
        raise DpError(
            f"epsilon={epsilon} cannot be honoured at delta={delta_value}: no finite sigma"
        )
    if sigma < sensitivity * _MIN_SIGMA_RATIO:
        raise DpError(
            f"epsilon={epsilon} cannot be honoured at delta={delta_value}: the required "
            "noise sigma underflows float precision (increase delta or lower epsilon)"
        )
    if gaussian_delta(epsilon, sigma, sensitivity) > delta_value * (1.0 + 1e-9):
        raise DpError(  # pragma: no cover - defensive, bisection should guarantee this
            f"epsilon={epsilon} cannot be honoured at delta={delta_value}"
        )
    return sigma


def achieved_epsilon(sigma: float, sensitivity: float, delta: float) -> float:
    """Smallest ``ε`` for which the chosen ``σ`` satisfies ``δ(ε, σ, Δ) <= delta``.

    ``δ(ε, σ, Δ)`` decreases as ``ε`` grows, so this is a bisection from the ε=0 limit
    (``2Φ(Δ/(2σ)) - 1``) upward.
    """
    sigma = _positive_finite(sigma, "sigma")
    sensitivity = _positive_finite(sensitivity, "sensitivity")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise DpError(f"delta must be a number, got {delta!r}")
    delta_value = float(delta)
    if not math.isfinite(delta_value) or not 0.0 < delta_value < 1.0:
        raise DpError(f"delta must be finite and in (0, 1), got {delta!r}")
    if _delta_at(0.0, sigma, sensitivity) <= delta_value:
        return 0.0
    high = max(sensitivity / sigma, 1.0)
    for _ in range(200):
        if _delta_at(high, sigma, sensitivity) <= delta_value:
            break
        high *= 2.0
    else:  # pragma: no cover
        return float("inf")
    low = 0.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle <= 0.0 or middle == low or middle == high:
            break
        if _delta_at(middle, sigma, sensitivity) <= delta_value:
            high = middle
        else:
            low = middle
    return float(high)


def report_guarantee(sigma: float, sensitivity: float, delta: float) -> dict[str, Any]:
    """Evaluator summary for a chosen ``σ`` at the requested ``δ``."""
    return {
        "accountant": "analytic-gaussian",
        "delta": float(delta),
        "sigma": float(sigma),
        "sensitivity": float(sensitivity),
        "achieved_epsilon": achieved_epsilon(sigma, sensitivity, delta),
    }


def clip_parameters(
    arrays: dict[str, np.ndarray], clip_norm: float
) -> tuple[dict[str, np.ndarray], float, float]:
    """Clip one party's parameter arrays jointly to L2 norm ``clip_norm``.

    Returns ``(clipped_arrays, original_l2_norm, scale)``; ``scale`` is ``1.0`` when the
    norm is already within the bound. Parameters are flattened in sorted array-name order
    so the norm is independent of dict insertion order.
    """
    clip_norm = _positive_finite(clip_norm, "clip_norm")
    if not isinstance(arrays, dict) or not arrays:
        raise DpError("clip_parameters needs a non-empty mapping of parameter arrays")
    names = sorted(arrays)
    flattened = [np.asarray(arrays[name], dtype=float).ravel() for name in names]
    norm = float(np.sqrt(sum(float(np.dot(part, part)) for part in flattened)))
    if not math.isfinite(norm):
        raise DpError("parameter arrays contain NaN/inf; clipping refused")
    if norm <= clip_norm:
        return (
            {name: np.asarray(arrays[name]).copy() for name in names},
            norm,
            1.0,
        )
    scale = clip_norm / norm
    clipped = {
        name: np.asarray(arrays[name], dtype=float) * scale for name in names
    }
    return clipped, norm, scale


def privatise_average(
    parties: list[dict[str, np.ndarray]],
    weights: list[float],
    *,
    epsilon: float,
    delta: float,
    clip_norm: float,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Clip per-party parameters, take the weighted mean and add analytic-Gaussian noise.

    One-shot mechanism on the released parameter vector; see the module docstring for the
    guarantee and its limits. ``weights`` must be positive and normalise to one (the
    aggregator normalises them); sensitivity is ``2 * clip_norm * max(weights)``.

    Returns:
        ``(noisy_arrays, dp_block)`` where ``dp_block`` carries mechanism, epsilon, delta,
        clip_norm, sensitivity, sigma, n_parties, max_weight, accountant and the evaluator
        check (achieved epsilon / delta at the chosen sigma).

    Raises:
        DpError: On invalid budget/weights, mismatched arrays, or non-finite parameters.
    """
    if not isinstance(parties, list) or len(parties) < 2:
        raise DpError("DP needs at least two parties")
    if len(weights) != len(parties):
        raise DpError("weights must align with the party list")
    clean_weights: list[float] = []
    for index, value in enumerate(weights):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DpError(f"weight {index} must be a number, got {value!r}")
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise DpError(f"weight {index} must be finite and positive, got {value!r}")
        clean_weights.append(number)
    total = sum(clean_weights)
    if abs(total - 1.0) > 1e-9:
        raise DpError(f"weights must normalise to 1 (got sum {total})")
    names = sorted(parties[0])
    if not names:
        raise DpError("party parameter dict is empty")
    for party in parties[1:]:
        if sorted(party) != names:
            raise DpError("all parties must supply the same parameter array names")
    for name in names:
        reference = np.asarray(parties[0][name]).shape
        for party in parties[1:]:
            if np.asarray(party[name]).shape != reference:
                raise DpError(
                    f"parameter {name!r} shapes differ across parties: "
                    f"{np.asarray(party[name]).shape} != {reference}"
                )

    clipped_parties: list[dict[str, np.ndarray]] = []
    clipped_count = 0
    for party in parties:
        clipped, norm, scale = clip_parameters(
            {name: party[name] for name in names}, clip_norm
        )
        if scale < 1.0:
            clipped_count += 1
        clipped_parties.append(clipped)

    if rng is not None and seed is not None:
        raise DpError("pass either rng or seed, not both")
    receiver = rng if rng is not None else np.random.default_rng(seed)

    sensitivity = 2.0 * float(clip_norm) * max(clean_weights)
    sigma = calibrate_gaussian(epsilon, delta, sensitivity)
    arrays: dict[str, np.ndarray] = {}
    for name in names:
        template = np.asarray(parties[0][name])
        weighted = np.zeros(template.shape, dtype=float)
        for party, weight in zip(clipped_parties, clean_weights, strict=True):
            weighted = weighted + weight * party[name]
        noise = receiver.normal(0.0, sigma, size=template.shape)
        noisy = weighted + noise
        if template.dtype.kind == "f":
            arrays[name] = noisy.astype(template.dtype, copy=False)
        else:
            arrays[name] = noisy
    delta_check = gaussian_delta(epsilon, sigma, sensitivity)
    block = {
        "mechanism": "gaussian",
        "accountant": "analytic-gaussian",
        "epsilon": float(epsilon),
        "delta": float(delta),
        "clip_norm": float(clip_norm),
        "sensitivity": float(sensitivity),
        "sigma": float(sigma),
        "n_parties": len(parties),
        "max_weight": float(max(clean_weights)),
        "clipped_parties": clipped_count,
        "seed": seed if seed is not None else ("provided_rng" if rng is not None else "os_entropy"),
        "check": {
            "delta": float(delta_check),
            "achieved_epsilon": float(achieved_epsilon(sigma, sensitivity, delta)),
            "delta_le_requested": bool(delta_check <= float(delta) * (1.0 + 1e-9)),
        },
    }
    return arrays, block


def dp_label(block: Any) -> str:
    """Human label for provenance surfaces: ``"DP: ε=…, δ=…"`` or ``"DP: none"``."""
    if block is None or block == "none":
        return "DP: none"
    if isinstance(block, dict):
        epsilon = block.get("epsilon")
        delta = block.get("delta")
        if epsilon is not None and delta is not None:
            return f"DP: ε={epsilon}, δ={delta}"
        return "DP: " + ", ".join(f"{key}={value}" for key, value in sorted(block.items()))
    return f"DP: {block}"
