"""Inputset calibration, Concrete compilation, and circuit profiling.

Phase 3 lives here: :class:`FHECompilerStage` calibrates the transformed inputset, compiles
the circuit (optionally capturing ``DebugArtifacts``), and runs the post-compilation
verification gate that compares plaintext, simulated and encrypted predictions.

The Phase 2.4 circuit profiler (:func:`hesurrogate.core.objective.circuit_profile`) is
re-exported because it is what the stage reports about every compiled circuit.
"""

from hesurrogate.compiler.stage import (
    CalibrationError,
    CalibrationReport,
    CompilationResult,
    FHECompilerStage,
    StageResult,
    VerificationError,
    VerificationReport,
)

__all__ = [
    "FHECompilerStage",
    "CalibrationReport",
    "CompilationResult",
    "VerificationReport",
    "StageResult",
    "CalibrationError",
    "VerificationError",
]
