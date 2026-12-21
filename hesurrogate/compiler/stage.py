"""Calibration, compilation and the post-compilation verification gate (plan §2 Phase 3).

The stage exists because a tuned model is not yet a deployable circuit, and the gap between
the two is exactly where FHE deployments go silently wrong:

1. **Calibration** decides the circuit's input bounds. Calibrate on data narrower than
   production data and inference overflows the quantisation grid — quietly, at serving time,
   long after the search reported a good score. :class:`CalibrationReport` measures the
   coverage against a reference distribution instead of assuming it.
2. **Compilation** lowers the quantised graph to MLIR and machine code. Optional
   :class:`concrete.fhe.DebugArtifacts` are captured here for audit (they are the same files
   concrete dumps on failure).
3. **Verification** compares the three different claims about a model's predictions:
   plaintext, simulated, and cryptographically executed. :class:`VerificationReport` keeps
   them apart — a gate that reports "passed" without saying which comparison passed would be
   worthless.

Claim discipline
----------------
``fhe="simulate"`` and ``fhe="execute"`` are different claims. The gate can run
simulation-only (Tier 1: cheap, no keys) or encrypted (Tier 2: keygen + real TFHE execution
on a handful of rows). Encrypted runs are required to use **at least two keygens**, because
the observed simulate-vs-execute divergence on rounding-heavy circuits rides on per-compile
key and PBS-table randomness (measured in AGENTS.md), and identical code and seed produced
different answers across runs. Decisions (labels / argmax) are compared exactly; numeric
outputs are compared against a tolerance.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.utils.validation import check_is_fitted

from hesurrogate.adapters.tfhers import normalise_ciphertext_format, require_tfhe_rs_support
from hesurrogate.core.objective import circuit_profile
from hesurrogate.core.split import SplitFHEPipeline, inputset_fingerprint

__all__ = [
    "CalibrationReport",
    "CompilationResult",
    "VerificationReport",
    "FHECompilerStage",
    "StageResult",
    "CalibrationError",
    "VerificationError",
]

#: Below this many calibration rows the circuit's bounds are usually too narrow. Matches
#: ``SplitFHEPipeline``'s own warning threshold so the two layers agree.
_MIN_CALIBRATION_ROWS = 20


class CalibrationError(ValueError):
    """Raised when a calibration inputset cannot honestly define a circuit."""


class VerificationError(RuntimeError):
    """Raised when the post-compilation gate fails and the caller asked for fail-fast."""


@dataclass
class CalibrationReport:
    """What the calibration inputset actually covers.

    Attributes:
        n_rows, n_features: Shape of the transformed inputset.
        fingerprint: SHA-256 of the exact bytes that shaped the circuit.
        bounds: ``{"min": [...], "max": [...]}`` of the transformed features.
        constant_features: Indices whose range is zero — their quantisation grid collapses
            to one value, so any inference-time variation overflows.
        reference: Coverage against a reference inputset (usually the full training set):
            the fraction of reference rows that fall inside the calibration range, per
            feature and in total. ``None`` when no reference was supplied.
        warnings: Human-readable findings, also emitted through :mod:`warnings`.
        ok: ``False`` when a finding invalidates the calibration (non-finite values, wrong
            width) rather than merely warning about it.
    """

    n_rows: int
    n_features: int
    fingerprint: str
    bounds: dict[str, list[float]]
    constant_features: list[int] = field(default_factory=list)
    reference: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe report, stored verbatim in the Phase 4 manifest."""
        return {
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "fingerprint": self.fingerprint,
            "bounds": self.bounds,
            "constant_features": list(self.constant_features),
            "reference": self.reference,
            "warnings": list(self.warnings),
            "ok": self.ok,
        }


@dataclass
class CompilationResult:
    """One ``compile()`` call: what it cost and what it produced."""

    is_compiled: bool
    seconds: float
    profile: dict[str, Any]
    compile_params: dict[str, Any]
    calibration_fingerprint: str | None = None
    artifacts_dir: str | None = None
    artifact_files: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe report: compile cost, circuit profile, artifacts, error."""
        return {
            "is_compiled": self.is_compiled,
            "seconds": self.seconds,
            "profile": self.profile,
            "compile_params": self.compile_params,
            "calibration_fingerprint": self.calibration_fingerprint,
            "artifacts_dir": self.artifacts_dir,
            "artifact_files": list(self.artifact_files),
            "error": self.error,
        }


@dataclass
class VerificationReport:
    """Three-way comparison of plaintext, simulated and encrypted predictions.

    Attributes:
        n_rows: Verification rows used (the plan's small holdout).
        comparisons: Per-comparison numbers: ``clear_vs_simulate`` always, plus
            ``simulate_vs_execute`` per keygen when ``compare_encrypted`` was set.
        failures: Human-readable reasons the gate failed; empty means passed.
        passed: Whether every required comparison stayed within tolerance.
        encrypted: Whether real encrypted execution was part of the evidence.
    """

    n_rows: int
    comparisons: dict[str, Any]
    failures: list[str] = field(default_factory=list)
    passed: bool = True
    encrypted: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe report: every comparison, its tolerance and the verdict."""
        return {
            "n_rows": self.n_rows,
            "comparisons": self.comparisons,
            "failures": list(self.failures),
            "passed": self.passed,
            "encrypted": self.encrypted,
        }


@dataclass
class StageResult:
    """The whole Phase 3 stage: calibration, compilation and verification."""

    calibration: CalibrationReport
    compilation: CompilationResult
    verification: VerificationReport | None = None

    @property
    def passed(self) -> bool:
        """Whether calibration, compilation and (when run) verification all succeeded."""
        return self.calibration.ok and self.compilation.is_compiled and (
            self.verification is None or self.verification.passed
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe report of the whole stage — the Phase 4 manifest input."""
        return {
            "passed": self.passed,
            "calibration": self.calibration.to_dict(),
            "compilation": self.compilation.to_dict(),
            "verification": None if self.verification is None else self.verification.to_dict(),
        }


class FHECompilerStage:
    """Turn a fitted, tuned pipeline into a verified circuit.

    Args:
        p_error, global_p_error: Forwarded to ``SplitFHEPipeline.compile`` (mutually
            exclusive — Concrete rejects both).
        rounding_threshold_bits: Accumulator rounding; only for terminal estimators whose
            ``compile`` accepts it (torch/Brevitas/ONNX adapters, not the sklearn).
        configuration: A ``concrete.fhe.Configuration`` instead of the explicit knobs.
        ciphertext_format: ``"concrete"`` (default) or ``"tfhe-rs"``. The radix format is
            **refused** here: on the concrete-python 2.10 pin it cannot be simulated,
            executed or imported, so a stage that produced one could not be verified
            (see :mod:`hesurrogate.adapters.tfhers`).
        device: Compilation device (``"cpu"``/``"cuda"``).
        capture_artifacts: Capture ``DebugArtifacts`` (MLIR, traced graphs, chosen
            parameters, environment) into ``artifacts_dir``.
        artifacts_dir: Where artifacts land. Defaults to ``<cwd>/.artifacts``.
        min_calibration_rows: Below this, calibration warns loudly.
        coverage_threshold: Minimum acceptable fraction of reference rows inside the
            calibration range, per feature. ``1.0`` means "every reference row must be
            inside the circuit's bounds", which is the only safe value for serving data
            that resembles the reference.
        strict: Turn calibration warnings into :class:`CalibrationError`.

    Side of the FHE boundary: **client-side / development-time**. Calibration data is
    plaintext by definition; the stage never ships it anywhere.
    """

    def __init__(
        self,
        *,
        p_error: float | None = None,
        global_p_error: float | None = None,
        rounding_threshold_bits: dict[str, Any] | None = None,
        configuration: Any = None,
        ciphertext_format: Any = None,
        device: str = "cpu",
        capture_artifacts: bool = False,
        artifacts_dir: str | Path | None = None,
        min_calibration_rows: int = _MIN_CALIBRATION_ROWS,
        coverage_threshold: float = 1.0,
        strict: bool = False,
    ) -> None:
        if p_error is not None and global_p_error is not None:
            raise ValueError(
                "p_error and global_p_error are mutually exclusive: they parameterise the "
                "same error budget at different granularity, and Concrete rejects both."
            )
        self.p_error = p_error
        self.global_p_error = global_p_error
        self.rounding_threshold_bits = rounding_threshold_bits
        self.configuration = configuration
        self.ciphertext_format = ciphertext_format
        self.device = device
        self.capture_artifacts = capture_artifacts
        self.artifacts_dir = artifacts_dir
        self.min_calibration_rows = int(min_calibration_rows)
        self.coverage_threshold = float(coverage_threshold)
        self.strict = bool(strict)

    # ------------------------------------------------------------- P3.1: calibrate
    def calibrate(
        self,
        pipeline: SplitFHEPipeline,
        X_calibration: Any,
        *,
        reference: Any = None,
    ) -> CalibrationReport:
        """Validate the inputset that will define the circuit's bounds.

        Args:
            pipeline: A **fitted** split pipeline.
            X_calibration: Raw client-side rows. They are transformed here through
                ``client_preprocessor`` — the report is about what enters the circuit, not
                about the raw columns.
            reference: Optional raw rows describing the distribution the circuit will see
                in production (e.g. the full training set or a holdout). Coverage is
                measured against them.

        Raises:
            CalibrationError: when the inputset cannot define a circuit (not fitted,
                wrong width, non-finite values) or, with ``strict=True``, when a warning
                about size or coverage was raised.
        """
        check_is_fitted(pipeline, attributes=["n_features_client_"])
        Xt = np.asarray(pipeline.calibration_inputset(X_calibration), dtype=np.float64)

        report = CalibrationReport(
            n_rows=int(Xt.shape[0]),
            n_features=int(Xt.shape[1]) if Xt.ndim == 2 else 0,
            fingerprint=inputset_fingerprint(Xt),
            bounds={
                "min": Xt.min(axis=0).tolist(),
                "max": Xt.max(axis=0).tolist(),
            },
        )
        findings: list[str] = []

        if Xt.ndim != 2:
            raise CalibrationError(f"calibration inputset must be 2-D, got shape {Xt.shape}")
        if not np.all(np.isfinite(Xt)):
            report.ok = False
            raise CalibrationError(
                "calibration inputset contains NaN/inf after preprocessing; a non-finite "
                "inputset cannot be quantised. Impute before transforming, on the client side."
            )
        if report.n_rows < self.min_calibration_rows:
            findings.append(
                f"only {report.n_rows} calibration rows (< {self.min_calibration_rows}): the "
                "circuit's input bounds and cryptographic parameters are derived from them, "
                "so too few rows usually means too-narrow bounds and silent overflow."
            )

        constant = np.flatnonzero(np.ptp(Xt, axis=0) == 0)
        report.constant_features = constant.tolist()
        if constant.size:
            findings.append(
                f"features at transformed indices {constant.tolist()} are constant across the "
                "calibration inputset; their quantisation grid collapses to a single value, so "
                "any variation at inference time overflows."
            )

        if reference is not None:
            Xref = np.asarray(pipeline.calibration_inputset(reference), dtype=np.float64)
            report.reference = self._coverage(Xt, Xref)
            below = [
                index
                for index, fraction in enumerate(report.reference["inside_range_per_feature"])
                if fraction < self.coverage_threshold
            ]
            if below:
                findings.append(
                    f"calibration range does not cover the reference distribution on features "
                    f"{below} (threshold {self.coverage_threshold}); reference rows outside the "
                    f"calibration range: "
                    f"{report.reference['outside_range_fraction']:.3f} of all values. Those "
                    "values land outside the quantisation grid at inference time."
                )

        report.warnings = findings
        for finding in findings:
            warnings.warn(finding, RuntimeWarning, stacklevel=2)
        if findings and self.strict:
            report.ok = False
            raise CalibrationError(
                "calibration is not acceptable (strict mode):\n  - " + "\n  - ".join(findings)
            )
        return report

    @staticmethod
    def _coverage(Xt: np.ndarray, Xref: np.ndarray) -> dict[str, Any]:
        """Fraction of reference values inside the calibration range, per feature."""
        low = Xt.min(axis=0)
        high = Xt.max(axis=0)
        inside = (Xref >= low) & (Xref <= high)
        per_feature = inside.mean(axis=0)
        return {
            "n_rows": int(Xref.shape[0]),
            "n_features": int(Xref.shape[1]),
            "inside_range_per_feature": per_feature.tolist(),
            "inside_range_fraction": float(inside.mean()),
            "outside_range_fraction": float(1.0 - inside.mean()),
            "worst_feature_index": int(np.argmin(per_feature)),
        }

    # -------------------------------------------------------------- P3.2: compile
    def compile(
        self,
        pipeline: SplitFHEPipeline,
        X_calibration: Any,
        *,
        artifacts_dir: str | Path | None = None,
    ) -> CompilationResult:
        """Compile the circuit on the validated inputset, optionally capturing artifacts.

        The inputset is transformed once here and handed to ``compile`` — the same array
        whose fingerprint the report records, so the manifest can later prove which data
        shaped the circuit.
        """
        check_is_fitted(pipeline, attributes=["n_features_client_"])
        # Validate the requested ciphertext format *before* the try: a refused format is a
        # caller error, not a compilation failure, and must not be reported as one.
        if normalise_ciphertext_format(self.ciphertext_format) != "concrete":
            require_tfhe_rs_support(pipeline.fhe_estimator)
        capture = self.capture_artifacts or artifacts_dir is not None
        artifacts = None
        directory = None
        if capture:
            from concrete.fhe import DebugArtifacts

            directory = Path(artifacts_dir or self.artifacts_dir or ".artifacts")
            artifacts = DebugArtifacts(directory)

        started = perf_counter()
        try:
            pipeline.compile(
                X_calibration,
                p_error=self.p_error,
                global_p_error=self.global_p_error,
                rounding_threshold_bits=self.rounding_threshold_bits,
                configuration=self.configuration,
                ciphertext_format=self.ciphertext_format,
                artifacts=artifacts,
                device=self.device,
            )
        except Exception as exc:  # noqa: BLE001 - a failed compile is a result, not a crash
            return CompilationResult(
                is_compiled=False,
                seconds=perf_counter() - started,
                profile=circuit_profile(pipeline),
                compile_params={},
                error=f"{type(exc).__name__}: {exc}",
                artifacts_dir=None if directory is None else str(directory),
            )
        seconds = perf_counter() - started

        files: list[str] = []
        if artifacts is not None:
            artifacts.export()
            files = sorted(
                str(path.relative_to(directory))
                for path in directory.rglob("*")
                if path.is_file()
            )

        summary = pipeline.fhe_summary()
        return CompilationResult(
            is_compiled=True,
            seconds=seconds,
            profile=circuit_profile(pipeline),
            compile_params=dict(summary.get("compile_params", {})),
            calibration_fingerprint=summary.get("calibration_fingerprint"),
            artifacts_dir=None if directory is None else str(directory),
            artifact_files=files,
        )

    # --------------------------------------------------------------- P3.3: verify
    def verify(
        self,
        pipeline: SplitFHEPipeline,
        X_verify: Any,
        *,
        tolerance: float = 0.0,
        decision_tolerance: float = 0.0,
        compare_encrypted: bool = False,
        repeats: int = 1,
        max_rows: int = 5,
    ) -> VerificationReport:
        """Compare plaintext, simulated and (optionally) encrypted predictions.

        Args:
            pipeline: A compiled split pipeline.
            X_verify: Raw client-side rows; the first ``max_rows`` are used.
            tolerance: Allowed ``max |a - b|`` on numeric outputs. ``0.0`` means exact.
            decision_tolerance: Allowed fraction of rows whose labels may differ.
            compare_encrypted: Also run ``fhe="execute"`` — keygen and real TFHE
                execution. Requires ``repeats >= 2`` (see the class docstring).
            repeats: Keygen repetitions. Each repeat force-regenerates keys and re-executes,
                so a passing gate is not the luck of one keygen.
            max_rows: Cap on verification rows (the plan's ``N = 1..5``).

        Raises:
            VerificationError: when ``compare_encrypted`` is requested with fewer than two
                keygens, when the circuit is not compiled, or when the gate fails and the
                stage was constructed with ``strict=True``.
        """
        if not pipeline.is_compiled:
            raise VerificationError(
                "verify() needs a compiled circuit; compile() first or use run()."
            )
        if compare_encrypted and repeats < 2:
            raise VerificationError(
                "encrypted verification needs at least two keygens (repeats >= 2): the "
                "observed simulate-vs-execute divergence rides on per-compile key and "
                "PBS-table randomness, so one keygen is not evidence of a stable gate."
            )

        n_rows = int(min(max(int(max_rows), 1), np.shape(X_verify)[0]))
        X = X_verify.iloc[:n_rows] if hasattr(X_verify, "iloc") else X_verify[:n_rows]

        clear = np.asarray(pipeline.predict_clear(X))
        simulated = np.asarray(pipeline.predict_simulate(X))
        comparisons: dict[str, Any] = {
            "clear_vs_simulate": _compare(clear, simulated, tolerance, decision_tolerance),
        }
        failures: list[str] = []
        for key, comparison in comparisons.items():
            failures.extend(_failures(key, comparison))

        if compare_encrypted:
            per_repeat = []
            for repeat in range(repeats):
                pipeline.fhe_circuit_.keygen(force=True)
                started = perf_counter()
                executed = np.asarray(pipeline.predict_fhe(X))
                seconds = perf_counter() - started
                comparison = _compare(simulated, executed, tolerance, decision_tolerance)
                comparison["keygen_repeat"] = repeat
                comparison["execute_seconds"] = seconds
                per_repeat.append(comparison)
                failures.extend(_failures(f"simulate_vs_execute[repeat={repeat}]", comparison))
            comparisons["simulate_vs_execute"] = per_repeat

        report = VerificationReport(
            n_rows=n_rows,
            comparisons=comparisons,
            failures=failures,
            passed=not failures,
            encrypted=bool(compare_encrypted),
        )
        if failures and self.strict:
            raise VerificationError(
                "post-compilation verification failed:\n  - " + "\n  - ".join(failures)
            )
        return report

    # ------------------------------------------------------------------- the stage
    def run(
        self,
        pipeline: SplitFHEPipeline,
        X_calibration: Any,
        X_verify: Any,
        *,
        reference: Any = None,
        artifacts_dir: str | Path | None = None,
        tolerance: float = 0.0,
        decision_tolerance: float = 0.0,
        compare_encrypted: bool = False,
        repeats: int = 1,
        max_rows: int = 5,
        require_verification: bool = True,
    ) -> StageResult:
        """Run calibrate → compile → verify and return every report.

        ``require_verification=False`` stops after compilation, which is what the Phase 4
        packaging path wants when the release gate is run separately.
        """
        calibration = self.calibrate(pipeline, X_calibration, reference=reference)
        compilation = self.compile(pipeline, X_calibration, artifacts_dir=artifacts_dir)
        verification = None
        if require_verification and compilation.is_compiled:
            verification = self.verify(
                pipeline,
                X_verify,
                tolerance=tolerance,
                decision_tolerance=decision_tolerance,
                compare_encrypted=compare_encrypted,
                repeats=repeats,
                max_rows=max_rows,
            )
        return StageResult(
            calibration=calibration, compilation=compilation, verification=verification
        )


def _compare(
    left: np.ndarray, right: np.ndarray, tolerance: float, decision_tolerance: float
) -> dict[str, Any]:
    """Compare two prediction arrays as labels *and* as numbers.

    Labels are compared exactly (that is the decision the model makes); numbers are
    compared against ``tolerance``. Reporting only one of the two hides the failure mode
    the other would catch: labels agreeing while probabilities drift, or a numeric
    agreement that flips a decision at a threshold.
    """
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape:
        return {
            "shape_mismatch": True,
            "left_shape": list(left.shape),
            "right_shape": list(right.shape),
            "decisions_equal": False,
            "decision_agreement": 0.0,
            "max_abs_diff": float("inf"),
            "passed": False,
        }
    numeric_left = left.astype(np.float64)
    numeric_right = right.astype(np.float64)
    decision_equal = bool(np.array_equal(left, right))
    agreement = float(np.mean(left == right)) if left.size else 1.0
    max_abs_diff = float(np.max(np.abs(numeric_left - numeric_right))) if left.size else 0.0
    return {
        "shape_mismatch": False,
        "decisions_equal": decision_equal,
        "decision_agreement": agreement,
        "max_abs_diff": max_abs_diff,
        "tolerance": float(tolerance),
        "decision_tolerance": float(decision_tolerance),
        "passed": (1.0 - agreement) <= decision_tolerance and max_abs_diff <= tolerance,
    }


def _failures(label: str, comparison: dict[str, Any]) -> list[str]:
    if comparison.get("shape_mismatch"):
        return [
            f"{label}: shape mismatch {comparison['left_shape']} vs {comparison['right_shape']}"
        ]
    problems: list[str] = []
    if not comparison["passed"]:
        problems.append(
            f"{label}: decision agreement {comparison['decision_agreement']:.3f} "
            f"(allowed disagreement {comparison['decision_tolerance']}), "
            f"max |diff| {comparison['max_abs_diff']:.6g} (tolerance {comparison['tolerance']})"
        )
    return problems
