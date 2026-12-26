"""Client-side pre-encryption guardrails and drift diagnostics (Phase G3.1).

Pure, dependency-light helpers used by :class:`hesurrogate.runtime.client.HEModelClient`.
They operate on the plaintext client-side calibration profile stored inside a
``.hebundle`` (``preprocessor.joblib`` → ``schema["calibration_profile"]``):

* :func:`input_range_report` compares raw client features and transformed features
  against the per-feature calibration min/max bounds and returns a structured report.
  It never encrypts and never talks to the server.
* :func:`psi_report` computes the Population Stability Index (PSI) per feature from the
  calibration decile bins plus reference proportions, giving teams a local drift signal
  without revealing anything to the server.

Nothing in this module imports ``concrete`` or ``torch``; everything stays on the client
side of the FHE boundary.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Relative slack on the min/max bound comparison (absorbs float round-trip noise).
_RANGE_REL_TOLERANCE = 1e-9

__all__ = ["input_range_report", "psi_report", "profile_summary"]


def _feature_name(names: list[str] | None, index: int) -> str:
    if names is not None and index < len(names):
        return names[index]
    return f"feature_{index}"


def _scope_block(
    profile: dict[str, Any] | None, scope: str, width: int
) -> tuple[dict[str, Any] | None, str | None]:
    """Return the validated per-scope profile block or a reason it is unusable."""
    if not isinstance(profile, dict):
        return None, "bundle has no calibration profile"
    block = profile.get(scope)
    if not isinstance(block, dict):
        return None, f"calibration profile has no {scope!r} block"
    mins = block.get("min")
    maxs = block.get("max")
    if not isinstance(mins, list) or not isinstance(maxs, list):
        return None, f"{scope!r} block lacks min/max lists"
    if len(mins) != width or len(maxs) != width:
        return (
            None,
            f"{scope!r} bounds have width {len(mins)}/{len(maxs)}, expected {width}",
        )
    if any(value is None for value in mins) or any(value is None for value in maxs):
        return None, f"{scope!r} block has features with no finite calibration values"
    try:
        block = dict(block)
        block["min"] = [float(value) for value in mins]
        block["max"] = [float(value) for value in maxs]
    except (TypeError, ValueError):
        return None, f"{scope!r} bounds are not numeric"
    return block, None


def input_range_report(
    X_raw: np.ndarray,
    X_transformed: np.ndarray,
    profile: dict[str, Any] | None,
    *,
    feature_names: list[str] | None = None,
    transformed_names: list[str] | None = None,
    policy: str = "warn",
) -> dict[str, Any]:
    """Structured per-feature calibration-range report for one client batch.

    Args:
        X_raw: Raw client features, shape ``(n_rows, n_client_features)``.
        X_transformed: Preprocessed features entering the circuit.
        profile: The bundle's client calibration profile (``schema["calibration_profile"]``).
        feature_names: Optional raw feature names for readable violations.
        transformed_names: Optional transformed feature names.
        policy: ``"off"``, ``"warn"`` or ``"reject"`` — echoed into the report.

    Returns:
        A JSON-safe report. ``profile_available`` is ``False`` when the bundle has no
        usable profile; ``violations`` lists every out-of-range column per scope with
        row indices and counts; ``ok`` is ``True`` when no violation was found.
    """
    raw = np.asarray(X_raw, dtype=np.float64)
    transformed = np.asarray(X_transformed, dtype=np.float64)
    report: dict[str, Any] = {
        "event": "pre_encryption_range_check",
        "policy": policy,
        "n_rows": int(raw.shape[0]) if raw.ndim == 2 else 0,
        "n_features": {
            "client": int(raw.shape[1]) if raw.ndim == 2 else 0,
            "transformed": int(transformed.shape[1]) if transformed.ndim == 2 else 0,
        },
        "profile_available": False,
        "profile_version": None,
        "calibration_n_rows": None,
        "checked_scopes": [],
        "unavailable_scopes": [],
        "violations": [],
        "ok": True,
        "message": "",
    }
    if not isinstance(profile, dict):
        report["message"] = (
            "no calibration profile in this bundle; pre-encryption range validation skipped"
        )
        return report
    report["profile_version"] = profile.get("profile_version")
    report["calibration_n_rows"] = profile.get("n_rows")

    scopes = (
        ("client", raw, feature_names, int(raw.shape[1]) if raw.ndim == 2 else 0),
        (
            "transformed",
            transformed,
            transformed_names,
            int(transformed.shape[1]) if transformed.ndim == 2 else 0,
        ),
    )
    for scope, values, names, width in scopes:
        block, reason = _scope_block(profile, scope, width)
        if block is None:
            report["unavailable_scopes"].append({"scope": scope, "reason": reason})
            continue
        report["checked_scopes"].append(scope)
        for index in range(width):
            calibration_min = block["min"][index]
            calibration_max = block["max"][index]
            column = values[:, index]
            tolerance = _RANGE_REL_TOLERANCE * max(
                1.0, abs(calibration_min), abs(calibration_max)
            )
            below = column < calibration_min - tolerance
            above = column > calibration_max + tolerance
            observed_min = float(column.min())
            observed_max = float(column.max())
            for kind, mask, bound in (
                ("below_min", below, calibration_min),
                ("above_max", above, calibration_max),
            ):
                count = int(np.count_nonzero(mask))
                if count == 0:
                    continue
                indices = np.flatnonzero(mask).tolist()
                if kind == "below_min":
                    excess = float(max(0.0, calibration_min - observed_min))
                else:
                    excess = float(max(0.0, observed_max - calibration_max))
                report["violations"].append(
                    {
                        "scope": scope,
                        "feature_index": index,
                        "feature": _feature_name(names, index),
                        "kind": kind,
                        "bound": float(bound),
                        "calibration_min": float(calibration_min),
                        "calibration_max": float(calibration_max),
                        "observed_min": observed_min,
                        "observed_max": observed_max,
                        "max_excess": excess,
                        "n_rows_out_of_range": count,
                        "row_indices": indices,
                    }
                )
    report["profile_available"] = bool(report["checked_scopes"])
    report["ok"] = not report["violations"]
    if not report["profile_available"]:
        report["message"] = (
            "no usable calibration bounds in this bundle; pre-encryption range "
            "validation skipped"
        )
    elif report["ok"]:
        report["message"] = (
            f"all {report['n_rows']} rows are inside the calibration bounds for "
            f"scopes {report['checked_scopes']}"
        )
    else:
        report["message"] = (
            f"{len(report['violations'])} out-of-range violation(s) across scopes "
            f"{report['checked_scopes']}"
        )
    return report


def _psi_block(
    values: np.ndarray,
    profile: dict[str, Any],
    scope: str,
    width: int,
    names: list[str] | None,
    threshold: float,
) -> dict[str, Any] | None:
    block, reason = _scope_block(profile, scope, width)
    if block is None:
        return None
    edges_list = block.get("psi_edges")
    reference_list = block.get("psi_reference_proportions")
    if (
        not isinstance(edges_list, list)
        or not isinstance(reference_list, list)
        or len(edges_list) != width
        or len(reference_list) != width
    ):
        return None
    balanced = {"stable": 0, "moderate": 0, "significant": 0}
    psi_values: list[float] = []
    flagged: list[dict[str, Any]] = []
    for index in range(width):
        edges = np.asarray(edges_list[index], dtype=np.float64)
        expected = np.asarray(reference_list[index], dtype=np.float64)
        if edges.ndim != 1 or edges.size == 0 or expected.ndim != 1 or expected.size == 0:
            return None
        column = values[:, index]
        actual_counts = np.bincount(
            np.searchsorted(edges, column, side="right"), minlength=expected.size
        ).astype(np.float64)
        actual = actual_counts / max(column.size, 1)
        expected = expected / max(expected.sum(), 1e-12)
        epsilon = 1e-6
        actual = np.clip(actual, epsilon, None)
        expected = np.clip(expected, epsilon, None)
        actual = actual / actual.sum()
        expected = expected / expected.sum()
        psi = float(np.sum((actual - expected) * np.log(actual / expected)))
        psi_values.append(psi)
        band = "stable" if psi < 0.1 else ("moderate" if psi < 0.25 else "significant")
        balanced[band] += 1
        if psi > threshold:
            flagged.append(
                {
                    "scope": scope,
                    "feature_index": index,
                    "feature": _feature_name(names, index),
                    "psi": psi,
                    "band": band,
                }
            )
    return {
        "scope": scope,
        "psi": psi_values,
        "features": [_feature_name(names, index) for index in range(width)],
        "max": float(max(psi_values)) if psi_values else None,
        "mean": float(np.mean(psi_values)) if psi_values else None,
        "bands": balanced,
        "flagged": flagged,
    }


def psi_report(
    X_raw: np.ndarray,
    X_transformed: np.ndarray,
    profile: dict[str, Any] | None,
    *,
    feature_names: list[str] | None = None,
    transformed_names: list[str] | None = None,
    threshold: float = 0.25,
) -> dict[str, Any]:
    """Client-side PSI drift report against the bundle's calibration reference bins.

    Args:
        X_raw: Raw client features for the batch.
        X_transformed: Preprocessed features for the same batch.
        profile: The bundle's client calibration profile.
        feature_names: Optional raw feature names.
        transformed_names: Optional transformed feature names.
        threshold: PSI above which a feature is flagged (default ``0.25``).

    Returns:
        JSON-safe report with ``scopes`` (``client`` and/or ``transformed``), per-feature
        PSI, band counts, flagged features, ``profile_available`` and ``flagged``.
    """
    raw = np.asarray(X_raw, dtype=np.float64)
    transformed = np.asarray(X_transformed, dtype=np.float64)
    report: dict[str, Any] = {
        "event": "drift",
        "method": "psi",
        "threshold": float(threshold),
        "n_rows": int(raw.shape[0]) if raw.ndim == 2 else 0,
        "profile_available": False,
        "scopes": {},
        "flagged_features": [],
        "flagged": False,
        "ok": True,
        "message": "",
    }
    if not isinstance(profile, dict):
        report["message"] = "no calibration profile in this bundle; drift report empty"
        return report
    raw_width = int(raw.shape[1]) if raw.ndim == 2 else 0
    transformed_width = int(transformed.shape[1]) if transformed.ndim == 2 else 0
    for scope, values, names, width in (
        ("client", raw, feature_names, raw_width),
        ("transformed", transformed, transformed_names, transformed_width),
    ):
        block = _psi_block(values, profile, scope, width, names, float(threshold))
        if block is not None:
            report["scopes"][scope] = block
            report["flagged_features"].extend(block["flagged"])
    report["profile_available"] = bool(report["scopes"])
    report["flagged"] = bool(report["flagged_features"])
    report["ok"] = not report["flagged"]
    if not report["profile_available"]:
        report["message"] = (
            "no usable PSI reference bins in this bundle; drift report unavailable"
        )
    elif report["flagged"]:
        report["message"] = (
            f"{len(report['flagged_features'])} feature scope(s) exceed PSI threshold "
            f"{report['threshold']}"
        )
    else:
        report["message"] = (
            f"all features below PSI threshold {report['threshold']}"
        )
    return report


def profile_summary(
    profile: dict[str, Any] | None,
    n_client: int,
    n_transformed: int,
) -> dict[str, Any]:
    """Compact JSON-safe summary of a calibration profile for ``health()``."""
    if not isinstance(profile, dict):
        return {"available": False, "reason": "no calibration profile in bundle"}
    client_block, client_reason = _scope_block(profile, "client", n_client)
    transformed_block, transformed_reason = _scope_block(
        profile, "transformed", n_transformed
    )
    return {
        "available": bool(client_block and transformed_block),
        "profile_version": profile.get("profile_version"),
        "n_rows": profile.get("n_rows"),
        "inputset_fingerprint": profile.get("inputset_fingerprint"),
        "client_features": None if client_block is None else n_client,
        "transformed_features": None if transformed_block is None else n_transformed,
        "reason": (
            None
            if client_block and transformed_block
            else "; ".join(r for r in (client_reason, transformed_reason) if r)
        ),
    }
