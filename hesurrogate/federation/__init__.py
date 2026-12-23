"""Federation: restricted model interchange, aggregation and multi-client serving helpers.

Side of the FHE boundary: **client / coordinator, plaintext**. Importing this package must not
import ``concrete`` or ``torch``: FHE backends are loaded lazily inside the functions that need
them (see :mod:`hesurrogate.federation.adapters`).
"""

from .adapters import card_to_estimator, card_to_fhe_estimator, export_model_card
from .aggregate import (
    PREPROCESSOR_SCHEME,
    STRATEGIES,
    AggregationError,
    AggregationResult,
    FederatedAggregator,
    check_preprocessor_match,
    identity_preprocessor_sha256,
    preprocessor_sha256,
    schema_sha256,
)
from .dp import (
    DP_SCHEME_VERSION,
    DpError,
    achieved_epsilon,
    calibrate_gaussian,
    clip_parameters,
    dp_label,
    gaussian_delta,
    privatise_average,
    report_guarantee,
)
from .model_card import (
    DEFAULT_MAX_BYTES,
    FAMILIES,
    SCHEMA_VERSION,
    ModelCard,
    ModelCardError,
    load_model_card,
    load_model_card_bytes,
    load_model_card_from_directory,
    model_card_sha256,
    save_model_card,
    validate_model_card,
)

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_MAX_BYTES",
    "FAMILIES",
    "ModelCard",
    "ModelCardError",
    "validate_model_card",
    "save_model_card",
    "load_model_card",
    "load_model_card_bytes",
    "load_model_card_from_directory",
    "model_card_sha256",
    "export_model_card",
    "card_to_estimator",
    "card_to_fhe_estimator",
    "AggregationError",
    "AggregationResult",
    "FederatedAggregator",
    "STRATEGIES",
    "PREPROCESSOR_SCHEME",
    "schema_sha256",
    "identity_preprocessor_sha256",
    "preprocessor_sha256",
    "check_preprocessor_match",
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
