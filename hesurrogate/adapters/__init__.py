"""Estimator adapters: Concrete ML catalogue, PyTorch/Brevitas QAT, ONNX.

Phase 1. Every adapter must expose the Concrete ML quantisation/compilation
interface so that ``SplitFHEPipeline`` can treat it as an opaque terminal step.

* :mod:`hesurrogate.adapters.catalog` — the ``concrete.ml.sklearn`` allow-list (21
  estimators) and the structural FHE contract.
* :mod:`hesurrogate.adapters.neural` — the torch (PTQ), Brevitas-QAT and ONNX adapters,
  i.e. the estimators whose ``compile()`` accepts ``rounding_threshold_bits``.

Importing this package imports neither ``concrete`` nor ``torch``: both modules keep
their backend imports inside functions, so manifest/registry tooling works on machines
without a compiled-concrete wheel.
"""

from hesurrogate.adapters.catalog import (
    EXCLUDED_FAMILIES,
    EstimatorInfo,
    UnsupportedEstimatorError,
    check_fhe_estimator,
    get_catalog,
    get_fhe_estimator,
    list_fhe_estimators,
)
from hesurrogate.adapters.neural import (
    ADAPTERS,
    BrevitasQATClassifier,
    BrevitasQATMLP,
    BrevitasQATRegressor,
    ONNXFHEAdapter,
    TorchPTQAdapter,
    get_neural_estimator,
    list_neural_estimators,
)
from hesurrogate.adapters.tfhers import (
    TFHERS_REQUIRED_N_BITS,
    TFHERS_SUPPORTED_ESTIMATORS,
    TFHERSError,
    normalise_ciphertext_format,
    require_tfhe_rs_support,
    tfhe_rs_status,
)

__all__ = [
    "get_catalog",
    "get_fhe_estimator",
    "list_fhe_estimators",
    "check_fhe_estimator",
    "EstimatorInfo",
    "UnsupportedEstimatorError",
    "EXCLUDED_FAMILIES",
    "ADAPTERS",
    "list_neural_estimators",
    "get_neural_estimator",
    "BrevitasQATMLP",
    "BrevitasQATClassifier",
    "BrevitasQATRegressor",
    "TorchPTQAdapter",
    "ONNXFHEAdapter",
    "TFHERSError",
    "TFHERS_REQUIRED_N_BITS",
    "TFHERS_SUPPORTED_ESTIMATORS",
    "normalise_ciphertext_format",
    "require_tfhe_rs_support",
    "tfhe_rs_status",
]
