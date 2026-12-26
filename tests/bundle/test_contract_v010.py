"""Frozen v0.1.0 contract: package version, .hebundle layout and schema-v2 manifest.

These assertions are the v0.1.0 freeze for the split-bundle contract. Changing any value
here is a contract change: bump the bundle format version or the release version and update
``docs/guides/bundles-and-registry.md`` in the same commit.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import hesurrogate
from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle import HEModelBundle, save_he_bundle
from hesurrogate.bundle.he_bundle import (
    ARTIFACT_ROLES,
    BUNDLE_FORMAT_VERSION,
    manifest_path,
    target_hardware,
    verify_he_bundle,
)
from hesurrogate.compiler.stage import FHECompilerStage
from hesurrogate.core.split import SplitFHEPipeline

FROZEN_VERSION = "0.1.0"
FROZEN_BUNDLE_FORMAT_VERSION = 1
FROZEN_MANIFEST_SCHEMA_VERSION = 2
FROZEN_ARTIFACT_ROLES = {
    "preprocessor.joblib": "client-preprocessor+feature-schema",
    "quantized_model.joblib": "server-estimator-state (re-compilation source)",
    "client.zip": "client-cryptographic-and-quantisation-specs",
    "server.zip": "server-compiled-circuit",
}
FROZEN_MANIFEST_KEYS = {
    "schema_version",
    "task_name",
    "created_at",
    "data",
    "preprocessing",
    "configuration",
    "evaluation_protocol",
    "seeds",
    "search_space",
    "evaluation_history_digest",
    "artifacts",
    "environment",
    "hardware",
    "git",
    "known_gaps",
    "leakage_warnings",
    "manifest_digest",
}
FROZEN_FHE_KEYS = {
    "engine",
    "concrete_ml_version",
    "concrete_python_version",
    "estimator",
    "estimator_role",
    "estimator_params",
    "bit_width_params",
    "n_bits",
    "compile_params",
    "ciphertext_format",
    "max_integer_bit_width",
    "programmable_bootstrap_count",
    "key_switch_count",
    "complexity",
    "op_counts",
    "calibration",
    "target",
    "verification",
    "stage_passed",
}
FROZEN_TARGET_KEYS = {"os", "arch", "device", "python", "concrete_python"}


def test_package_version_is_frozen():
    assert hesurrogate.__version__ == FROZEN_VERSION


def test_artifact_catalogue_is_frozen():
    assert BUNDLE_FORMAT_VERSION == FROZEN_BUNDLE_FORMAT_VERSION
    assert ARTIFACT_ROLES == FROZEN_ARTIFACT_ROLES


def test_manifest_matches_the_frozen_schema_v2_contract(tmp_path):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.0, 1.0, size=(40, 3)), rng.normal(3.0, 1.0, size=(40, 3))])
    y = np.array([0] * 40 + [1] * 40)
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator(
                    "DecisionTreeClassifier", n_bits=4, max_depth=3, random_state=0
                ),
            ),
        ]
    ).fit(Xtr, ytr)
    stage = FHECompilerStage()
    result = stage.run(pipeline, Xtr, Xte)
    bundle = HEModelBundle(
        pipeline=pipeline, task_name="contract", stage=result, dataset_fingerprint="deadbeef"
    )
    path = save_he_bundle(bundle, tmp_path / "contract.hebundle")

    assert {item.name for item in path.iterdir()} == set(FROZEN_ARTIFACT_ROLES) | {
        "contract.hebundle.manifest.json"
    }
    assert manifest_path(path).name == "contract.hebundle.manifest.json"

    payload = json.loads(manifest_path(path).read_text())
    assert payload["schema_version"] == FROZEN_MANIFEST_SCHEMA_VERSION
    assert FROZEN_MANIFEST_KEYS <= set(payload)
    assert payload["configuration"]["bundle_format_version"] == FROZEN_BUNDLE_FORMAT_VERSION
    fhe = payload["configuration"]["fhe"]
    assert FROZEN_FHE_KEYS <= set(fhe)
    assert fhe["engine"] == "concrete-ml"
    assert fhe["ciphertext_format"] == "concrete"
    assert set(fhe["target"]) == FROZEN_TARGET_KEYS
    assert fhe["target"] == target_hardware()

    artifacts = {entry["path"]: entry for entry in payload["artifacts"]}
    assert set(artifacts) == set(FROZEN_ARTIFACT_ROLES)
    for path_name, entry in artifacts.items():
        assert set(entry) == {"path", "role", "sha256", "bytes"}
        assert entry["role"] == FROZEN_ARTIFACT_ROLES[path_name]
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] > 0

    verdict = verify_he_bundle(path)
    assert verdict["verified"] is True
