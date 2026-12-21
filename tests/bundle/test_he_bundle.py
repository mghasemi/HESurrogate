"""Tests for `HEModelBundle` and `HEModelRegistry` (plan §2 Phase 4).

The load-bearing assertions: the bundle is a self-contained, checksummed directory; a
tampered artifact is refused; the saved quantised model really recompiles (so the
cross-architecture hook is not a promise without a mechanism); and promotion is *blocked*
across architectures rather than warned about.
"""

from __future__ import annotations

import json
import re
import shutil

import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import (
    ARTIFACT_ROLES,
    HEBundleIntegrityError,
    HEBundleState,
    HEModelBundle,
    load_he_bundle,
    manifest_path,
    save_he_bundle,
    target_hardware,
    verify_he_bundle,
)
from hesurrogate.bundle.mlflow_adapter import (
    MLFLOW_EXTRA,
    export_mlflow_he,
    mlflow_artifact_payload,
)
from hesurrogate.bundle.registry import ArchitectureMismatchError, HEModelRegistry
from hesurrogate.compiler.stage import FHECompilerStage
from hesurrogate.core.split import SplitFHEPipeline


def _data(n: int = 40, d: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, size=(n, d)), rng.normal(3.0, 1.0, size=(n, d))])
    y = np.array([0] * n + [1] * n)
    return train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)


def _compiled_tree(Xtr, ytr, Xte):
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator("DecisionTreeClassifier", n_bits=4, max_depth=3, random_state=0),
            ),
        ]
    ).fit(Xtr, ytr)
    stage = FHECompilerStage()
    result = stage.run(pipeline, Xtr, Xte)
    return pipeline, result


@pytest.fixture(scope="module")
def saved_bundle(tmp_path_factory):
    Xtr, Xte, ytr, _ = _data()
    pipeline, stage = _compiled_tree(Xtr, ytr, Xte)
    root = tmp_path_factory.mktemp("bundle")
    bundle = HEModelBundle(
        pipeline=pipeline,
        task_name="toy",
        metrics={"accuracy_simulate": 0.94},
        stage=stage,
        dataset_fingerprint="deadbeef",
    )
    path = save_he_bundle(bundle, root / "toy.hebundle")
    return {"path": path, "bundle": bundle, "Xtr": Xtr, "Xte": Xte}


# ------------------------------------------------------------------- layout
def test_bundle_directory_holds_every_artifact(saved_bundle):
    path = saved_bundle["path"]
    names = {item.name for item in path.iterdir()}
    assert set(ARTIFACT_ROLES) <= names
    assert manifest_path(path).is_file()
    assert path.name == "toy.hebundle"


def test_manifest_records_checksums_and_fhe_provenance(saved_bundle):
    payload = json.loads(manifest_path(saved_bundle["path"]).read_text())
    artifacts = {entry["path"]: entry for entry in payload["artifacts"]}
    assert set(artifacts) == set(ARTIFACT_ROLES)
    for entry in artifacts.values():
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] > 0

    fhe = payload["configuration"]["fhe"]
    assert fhe["engine"] == "concrete-ml"
    assert fhe["concrete_ml_version"]
    assert fhe["max_integer_bit_width"] > 0
    assert fhe["programmable_bootstrap_count"] >= 0
    assert len(fhe["calibration"]["fingerprint"]) == 64
    assert fhe["calibration"]["n_rows"] == saved_bundle["Xtr"].shape[0]
    assert fhe["target"] == target_hardware()
    assert payload["data"]["dataset_fingerprint"] == "deadbeef"
    # The gate did not run encrypted, so the manifest must say so rather than imply it did.
    assert any("no encrypted execution" in gap for gap in payload["known_gaps"])
    json.dumps(payload)


def test_save_refuses_an_uncompiled_pipeline(tmp_path):
    Xtr, Xte, ytr, _ = _data()
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=200)),
        ]
    ).fit(Xtr, ytr)
    with pytest.raises(HEBundleState, match="compiled circuit"):
        HEModelBundle(pipeline=pipeline).save(tmp_path / "x.hebundle")


def test_save_refuses_to_overwrite_without_permission(saved_bundle, tmp_path):
    with pytest.raises(HEBundleState, match="already exists"):
        save_he_bundle(saved_bundle["bundle"], saved_bundle["path"])


# ------------------------------------------------------------------ verify/load
def test_verify_accepts_an_untouched_bundle(saved_bundle):
    verdict = verify_he_bundle(saved_bundle["path"])
    assert verdict["verified"] is True
    assert verdict["target"]["arch"] == target_hardware()["arch"]
    assert {entry["path"] for entry in verdict["artifacts"]} == set(ARTIFACT_ROLES)


def test_verify_refuses_a_flipped_byte(saved_bundle, tmp_path):
    copy = tmp_path / "tampered.hebundle"
    shutil.copytree(saved_bundle["path"], copy)
    server = copy / "server.zip"
    blob = bytearray(server.read_bytes())
    blob[len(blob) // 2] ^= 0xFF
    server.write_bytes(bytes(blob))

    with pytest.raises(HEBundleIntegrityError, match="checksum mismatch"):
        verify_he_bundle(copy)
    with pytest.raises(HEBundleIntegrityError):
        load_he_bundle(copy)


def test_verify_refuses_a_bundle_without_a_manifest(saved_bundle, tmp_path):
    copy = tmp_path / "bare.hebundle"
    shutil.copytree(saved_bundle["path"], copy)
    manifest_path(copy).unlink()
    with pytest.raises(HEBundleIntegrityError, match="no manifest"):
        verify_he_bundle(copy)


def test_loaded_bundle_reproduces_plaintext_predictions(saved_bundle):
    loaded = load_he_bundle(saved_bundle["path"])
    assert loaded.pipeline.is_compiled is False          # the circuit is server.zip
    assert loaded.task_name == "toy"
    assert loaded.metrics == {"accuracy_simulate": 0.94}
    np.testing.assert_array_equal(
        loaded.pipeline.predict_clear(saved_bundle["Xte"]),
        saved_bundle["bundle"].pipeline.predict_clear(saved_bundle["Xte"]),
    )


def test_saved_quantized_model_recompiles_losslessly(saved_bundle):
    loaded = load_he_bundle(saved_bundle["path"])
    recompiled = loaded.recompile(saved_bundle["Xtr"])
    assert recompiled.pipeline.is_compiled is True
    np.testing.assert_array_equal(
        recompiled.pipeline.predict_simulate(saved_bundle["Xte"]),
        saved_bundle["bundle"].pipeline.predict_simulate(saved_bundle["Xte"]),
    )


# -------------------------------------------------------------------- registry
def test_registry_registers_and_loads_a_version(saved_bundle, tmp_path):
    registry = HEModelRegistry(tmp_path / "registry")
    version = registry.register(saved_bundle["bundle"])

    assert registry.version_state("toy", version) == "candidate"
    assert registry.version_target("toy", version) == target_hardware()
    assert registry.bundle_path("toy", version).is_dir()
    loaded = registry.load_version("toy", version)
    assert loaded.estimator_name == "DecisionTreeClassifier"


def test_promotion_is_blocked_across_architectures(saved_bundle, tmp_path):
    registry = HEModelRegistry(tmp_path / "registry")
    version = registry.register(saved_bundle["bundle"])

    # Simulate a bundle that was compiled elsewhere.
    saved_target = target_hardware()
    foreign = dict(saved_target, arch="arm64")
    index = registry._read_index()
    index["models"]["toy"]["versions"][version]["target"] = foreign
    registry._write_index(index)

    with pytest.raises(ArchitectureMismatchError, match="refusing to promote"):
        registry.promote("toy", version, "staging")
    # The state is untouched: a refused promotion must not half-apply.
    assert registry.version_state("toy", version) == "candidate"


def test_recompilation_path_registers_and_promotes_a_new_circuit(saved_bundle, tmp_path):
    registry = HEModelRegistry(tmp_path / "registry")
    version = registry.register(saved_bundle["bundle"])
    index = registry._read_index()
    index["models"]["toy"]["versions"][version]["target"] = dict(
        target_hardware(), arch="arm64"
    )
    registry._write_index(index)

    promoted = registry.promote(
        "toy", version, "staging", X_calibration=saved_bundle["Xtr"]
    )
    assert promoted != version
    assert registry.version_state("toy", promoted) == "staging"
    assert registry.version_target("toy", promoted) == target_hardware()
    history = registry._read_index()["models"]["toy"]["history"]
    assert any(event["action"] == "recompile" for event in history)


def test_allow_cross_architecture_moves_the_record_only(saved_bundle, tmp_path):
    registry = HEModelRegistry(tmp_path / "registry")
    version = registry.register(saved_bundle["bundle"])
    index = registry._read_index()
    index["models"]["toy"]["versions"][version]["target"] = dict(
        target_hardware(), arch="arm64"
    )
    registry._write_index(index)

    assert (
        registry.promote("toy", version, "archived", allow_cross_architecture=True) == version
    )
    assert registry.version_state("toy", version) == "archived"
    # The recorded target still says arm64: the record was moved, not the circuit.
    assert registry.version_target("toy", version)["arch"] == "arm64"


# --------------------------------------------------------------------- mlflow
def test_mlflow_descriptor_is_pure_and_complete(saved_bundle):
    payload = mlflow_artifact_payload(saved_bundle["bundle"])
    json.dumps(payload)
    assert payload["flavor"] == "hesurrogate.split-fhe"
    assert payload["target"] == target_hardware()
    assert payload["fhe"]["calibration"]["n_rows"] == saved_bundle["Xtr"].shape[0]
    assert payload["metrics"] == {"accuracy_simulate": 0.94}


def test_mlflow_export_names_the_extra_when_missing(saved_bundle):
    mlflow_installed = True
    try:
        import mlflow  # noqa: F401
    except ImportError:
        mlflow_installed = False
    if mlflow_installed:  # pragma: no cover - environment dependent
        pytest.skip("mlflow is installed; the missing-extra path cannot be exercised")
    with pytest.raises(ImportError, match=re.escape(MLFLOW_EXTRA)):
        export_mlflow_he(saved_bundle["bundle"], saved_bundle["path"])
