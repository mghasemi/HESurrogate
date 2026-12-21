"""Simulation-backed explainability, ALE, SALib sensitivity, conformal intervals.

Phase 5. Every diagnostic queries ``SplitFHEPipeline.predict_simulate`` through
:class:`~hesurrogate.explain.predictor.SimulationPredictor`, so explanations describe
the quantised decision boundary (and PBS noise) rather than the float model. Each
result records the mode that produced it.

Boundary: reference data is raw client-side data and the plaintext preprocessor runs
client-side; only the terminal estimator is quantised. ``SALib``, ``matplotlib`` and
``lualatex`` are optional and imported inside the functions that need them — importing
this package pulls neither ``concrete`` nor ``torch``.
"""

from hesurrogate.explain.ale import ALECurve, accumulated_local_effects, ale_curve
from hesurrogate.explain.conformal import (
    ConformalPredictionSet,
    ConformalRegressionInterval,
    split_conformal_prediction_sets,
    split_conformal_regression_interval,
)
from hesurrogate.explain.fidelity import (
    FHEFidelityReport,
    circuit_statistics,
    fhe_fidelity_report,
)
from hesurrogate.explain.importance import (
    LocalExplanation,
    PartialDependence,
    PermutationImportance,
    local_explanations,
    partial_dependence,
    permutation_importance,
)
from hesurrogate.explain.nested import NestedCVResult, nested_cv_score
from hesurrogate.explain.predictor import CLAIMS, SimulationPredictor, as_predictor
from hesurrogate.explain.report import DiagnosticEntry, ExplainabilityReport, build_report
from hesurrogate.explain.sensitivity import SensitivityResult, sensitivity_indices

__all__ = [
    "ALECurve",
    "CLAIMS",
    "ConformalPredictionSet",
    "ConformalRegressionInterval",
    "DiagnosticEntry",
    "ExplainabilityReport",
    "FHEFidelityReport",
    "LocalExplanation",
    "NestedCVResult",
    "PartialDependence",
    "PermutationImportance",
    "SensitivityResult",
    "SimulationPredictor",
    "accumulated_local_effects",
    "ale_curve",
    "as_predictor",
    "build_report",
    "circuit_statistics",
    "fhe_fidelity_report",
    "local_explanations",
    "nested_cv_score",
    "partial_dependence",
    "permutation_importance",
    "sensitivity_indices",
    "split_conformal_prediction_sets",
    "split_conformal_regression_interval",
]
