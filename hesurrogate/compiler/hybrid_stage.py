"""Calibration, compilation and the simulate-vs-float gate for hybrid pipelines.

Mirrors :class:`hesurrogate.compiler.stage.FHECompilerStage` for the structure where the
client holds the model and only named segments are compiled. Encryption is **not**
verified here: a hybrid client cannot simulate from a saved bundle without the runtime
(concrete's ``init_client`` downloads specs and uploads keys), so the encrypted gate belongs
to P6.2b.2.

Boundary: calibration rows are plaintext client-side features; compile/simulate run in the
development process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hesurrogate.adapters.hybrid import HybridPipelineError, HybridSplitPipeline

__all__ = [
    "HybridCalibrationReport",
    "HybridCompilerStage",
    "HybridStageResult",
    "HybridVerificationReport",
]

#: Below this many rows a hybrid calibration set is unlikely to cover the feature range.
_MIN_CALIBRATION_ROWS_WARN = 10


@dataclass
class HybridCalibrationReport:
    """What the calibration inputset looked like.

    Attributes:
        ok: No blocking problem was found.
        n_rows, n_features: Shape of the inputset.
        warnings: Human-readable concerns (small inputset, constant features).
    """

    ok: bool
    n_rows: int
    n_features: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "warnings": list(self.warnings),
        }


@dataclass
class HybridVerificationReport:
    """Decision agreement between the float model and the simulated segments.

    Attributes:
        n_rows: Rows compared.
        decisions_agree_fraction: Fraction of identical labels (classifier) or values
            inside ``value_tolerance`` (regressor).
        value_tolerance: Allowed absolute difference for regressors.
        failures: Reasons the gate fails (empty means it passed).
        passed: ``not failures``.
        modules: Per-module circuit counters from the compiled pipeline.
    """

    n_rows: int
    decisions_agree_fraction: float
    value_tolerance: float
    failures: list[str] = field(default_factory=list)
    passed: bool = True
    modules: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "decisions_agree_fraction": self.decisions_agree_fraction,
            "value_tolerance": self.value_tolerance,
            "failures": list(self.failures),
            "passed": self.passed,
            "modules": list(self.modules),
        }


@dataclass
class HybridStageResult:
    """Calibration + compilation + verification for one hybrid pipeline."""

    calibration: HybridCalibrationReport
    verification: HybridVerificationReport
    summary: dict[str, Any]

    @property
    def passed(self) -> bool:
        return self.calibration.ok and self.verification.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration.to_dict(),
            "verification": self.verification.to_dict(),
            "summary": dict(self.summary),
            "passed": self.passed,
        }


class HybridCompilerStage:
    """Development-time stage for a :class:`HybridSplitPipeline`.

    Args:
        strict: Raise instead of returning a failing report.
        decision_tolerance: Allowed fraction of rows whose decisions differ between float
            and simulated execution. ``0.0`` means bit-identical decisions.
        min_calibration_rows: Row count below which calibration warns.
    """

    def __init__(
        self,
        *,
        strict: bool = False,
        decision_tolerance: float = 0.0,
        min_calibration_rows: int = _MIN_CALIBRATION_ROWS_WARN,
    ) -> None:
        self.strict = bool(strict)
        self.decision_tolerance = float(decision_tolerance)
        self.min_calibration_rows = int(min_calibration_rows)

    def _check_pipeline(self, pipeline: Any) -> HybridSplitPipeline:
        if not isinstance(pipeline, HybridSplitPipeline):
            raise HybridPipelineError(
                f"HybridCompilerStage needs a HybridSplitPipeline, got {type(pipeline).__name__}"
            )
        return pipeline

    # ---------------------------------------------------------------- calibrate
    def calibrate(self, pipeline: HybridSplitPipeline, X: Any) -> HybridCalibrationReport:
        """Validate the plaintext calibration inputset.

        Raises:
            HybridPipelineError: On a non-2-D or non-finite inputset.
        """
        self._check_pipeline(pipeline)
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2:
            raise HybridPipelineError(f"calibration inputset must be 2-D, got {matrix.shape}")
        if matrix.shape[0] < 1:
            raise HybridPipelineError("calibration inputset is empty")
        if not np.all(np.isfinite(matrix)):
            raise HybridPipelineError(
                "calibration inputset contains NaN/inf; impute before compiling"
            )
        warnings: list[str] = []
        if matrix.shape[0] < self.min_calibration_rows:
            warnings.append(
                f"only {matrix.shape[0]} calibration rows: concrete derives each segment's "
                "input shape from one forward pass, but the quantisation bounds still come "
                "from this data — narrow bounds overflow at inference time."
            )
        constant = np.flatnonzero(np.ptp(matrix, axis=0) == 0)
        if constant.size:
            warnings.append(
                f"features at indices {constant.tolist()} are constant across the inputset; "
                "their quantisation grid collapses to one value."
            )
        report = HybridCalibrationReport(
            ok=True, n_rows=int(matrix.shape[0]), n_features=int(matrix.shape[1]),
            warnings=warnings,
        )
        if warnings and self.strict:
            report.ok = False
            raise HybridPipelineError(
                "strict calibration failed:\n  - " + "\n  - ".join(warnings)
            )
        return report

    # ----------------------------------------------------------------- compile
    def compile(
        self, pipeline: HybridSplitPipeline, X: Any, **compile_kwargs: Any
    ) -> HybridSplitPipeline:
        """Compile every designated segment on the first row of ``X``."""
        self._check_pipeline(pipeline)
        pipeline.compile(X, **compile_kwargs)
        return pipeline

    # ------------------------------------------------------------------ verify
    def verify(
        self,
        pipeline: HybridSplitPipeline,
        X_verify: Any,
        *,
        max_rows: int = 5,
        decision_tolerance: float | None = None,
        value_tolerance: float = 1e-6,
    ) -> HybridVerificationReport:
        """Compare float and simulated decisions on a small holdout.

        Args:
            pipeline: A compiled hybrid pipeline (in the process that compiled it).
            X_verify: Raw client-side rows.
            max_rows: Row cap (the plan's ``N = 1..5`` discipline).
            decision_tolerance: Overrides the stage's tolerance.
            value_tolerance: Allowed absolute difference for a regressor's values.
        """
        self._check_pipeline(pipeline)
        if not pipeline.is_compiled:
            raise HybridPipelineError("verify() needs compiled segments; compile() first")
        tolerance = (
            self.decision_tolerance if decision_tolerance is None else float(decision_tolerance)
        )
        rows = np.asarray(X_verify, dtype=float)
        rows = rows[: int(max(1, min(int(max_rows), rows.shape[0])))]
        float_pred = np.asarray(pipeline.predict_float(rows))
        simulated = np.asarray(pipeline.predict_simulate(rows))
        if pipeline.task == "classifier":
            agreement = float(np.mean(float_pred == simulated))
        else:
            differences = np.abs(float_pred.astype(float) - simulated.astype(float))
            agreement = float(np.mean(differences <= value_tolerance))
        failures: list[str] = []
        if (1.0 - agreement) > tolerance:
            failures.append(
                f"float-vs-simulated decisions disagree on {1.0 - agreement:.2%} of "
                f"{len(rows)} rows (tolerance {tolerance:.2%})"
            )
        report = HybridVerificationReport(
            n_rows=int(len(rows)),
            decisions_agree_fraction=agreement,
            value_tolerance=float(value_tolerance),
            failures=failures,
            passed=not failures,
            modules=pipeline.modules_report(),
        )
        if failures and self.strict:
            raise HybridPipelineError(
                "hybrid verification failed:\n  - " + "\n  - ".join(failures)
            )
        return report

    # -------------------------------------------------------------------- run
    def run(
        self,
        pipeline: HybridSplitPipeline,
        X_calibration: Any,
        X_verify: Any,
        **compile_kwargs: Any,
    ) -> HybridStageResult:
        """calibrate → compile → verify, returning every report."""
        calibration = self.calibrate(pipeline, X_calibration)
        self.compile(pipeline, X_calibration, **compile_kwargs)
        verification = self.verify(pipeline, X_verify)
        return HybridStageResult(
            calibration=calibration,
            verification=verification,
            summary=pipeline.fhe_summary(),
        )
