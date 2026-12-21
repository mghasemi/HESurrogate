"""Split-artifact packaging, schema-v2 manifests, and the architecture-aware registry.

Phase 4: :class:`HEModelBundle` (``preprocessor.joblib`` + ``client.zip`` +
``server.zip`` + ``quantized_model.joblib`` + manifest), the schema-v2 provenance block
recorded with it, :class:`HEModelRegistry` with architecture-gated promotion, and the
optional MLflow adapter.
"""

from hesurrogate.bundle.he_bundle import (
    BUNDLE_FORMAT_VERSION,
    HEBundleIntegrityError,
    HEBundleState,
    HEModelBundle,
    fhe_provenance,
    load_he_bundle,
    manifest_path,
    save_he_bundle,
    target_hardware,
    verify_he_bundle,
)
from hesurrogate.bundle.mlflow_adapter import export_mlflow_he, mlflow_artifact_payload
from hesurrogate.bundle.registry import ArchitectureMismatchError, HEModelRegistry

__all__ = [
    "HEModelBundle",
    "HEModelRegistry",
    "HEBundleIntegrityError",
    "HEBundleState",
    "ArchitectureMismatchError",
    "save_he_bundle",
    "load_he_bundle",
    "verify_he_bundle",
    "manifest_path",
    "fhe_provenance",
    "target_hardware",
    "export_mlflow_he",
    "mlflow_artifact_payload",
    "BUNDLE_FORMAT_VERSION",
]
