"""Hybrid bundle layout, verification gates, and client-model loading."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from hesurrogate.bundle.hybrid_bundle import (
    CLIENT_MODEL_FILENAME,
    COMPLETE_MODEL_FILENAME,
    HybridBundleError,
    HybridHEBundle,
    hybrid_manifest_path,
    load_hybrid_client_model,
    verify_hybrid_bundle,
)
from tests.hybrid.conftest import features, make_mlp


def test_layout_and_manifest(hybrid_bundle):
    path = hybrid_bundle["path"]
    names = {item.name for item in path.rglob("*") if item.is_file()}
    assert CLIENT_MODEL_FILENAME in names
    assert not any(name == COMPLETE_MODEL_FILENAME for name in names)
    assert any(name == "client.zip" for name in names)
    assert any(name == "server.zip" for name in names)
    assert (path / "mlp" / "linear1").is_dir(), "circuits must sit under <model_name>/"

    verdict = verify_hybrid_bundle(path)
    assert verdict["verified"] is True
    assert verdict["structure"] == "hybrid"
    assert verdict["modules"] == ["linear1"]
    assert verdict["model_version"] == "v1"
    assert verdict["complete_model"]["omitted"] is True
    assert len(verdict["complete_model"]["sha256"]) == 64

    payload = json.loads(hybrid_manifest_path(path).read_text(encoding="utf-8"))
    configuration = payload["configuration"]
    assert configuration["structure"] == "hybrid"
    assert configuration["fhe"]["module_profiles"]["linear1"]["shapes"]
    roles = {entry["role"] for entry in payload["artifacts"]}
    assert {"client_model", "client_spec", "server_circuit"} <= roles
    json.dumps(payload)


def test_verification_rejects_a_tampered_circuit(hybrid_bundle, tmp_path):
    copy = tmp_path / "tampered.hybridbundle"
    shutil.copytree(hybrid_bundle["path"], copy)
    target = next(copy.rglob("server.zip"))
    target.write_bytes(target.read_bytes() + b"\x00")
    with pytest.raises(HybridBundleError, match="checksum mismatch"):
        verify_hybrid_bundle(copy)


def test_verification_refuses_full_model_weights(hybrid_bundle, tmp_path):
    copy = tmp_path / "leaky.hybridbundle"
    shutil.copytree(hybrid_bundle["path"], copy)
    (copy / COMPLETE_MODEL_FILENAME).write_bytes(b"weights")
    with pytest.raises(HybridBundleError, match="must never be shipped"):
        verify_hybrid_bundle(copy)


def test_save_requires_compiled_segments_and_respects_overwrite(hybrid_bundle, tmp_path):
    from hesurrogate.adapters.hybrid import HybridSplitPipeline

    fresh = HybridSplitPipeline(make_mlp(), ["linear1"])
    with pytest.raises(HybridBundleError, match="compiled remote modules"):
        HybridHEBundle(pipeline=fresh).save(tmp_path / "x.hybridbundle")

    compiled = HybridSplitPipeline(make_mlp(), ["linear1"])
    compiled.compile(features(2), n_bits=4)
    with pytest.raises(HybridBundleError, match="already exists"):
        HybridHEBundle(pipeline=compiled).save(hybrid_bundle["path"])


def test_client_model_loads_into_the_hybrid_wrapper(hybrid_bundle):
    loaded = load_hybrid_client_model(hybrid_bundle["path"], make_mlp())
    assert loaded["modules"] == ["linear1"]
    saved = torch.load(
        hybrid_bundle["path"] / CLIENT_MODEL_FILENAME, weights_only=True
    )
    # The saved dict carries the non-remote weights only; the remote placeholder keeps
    # freshly initialised parameters that must never be mistaken for trained weights.
    assert "linear2.weight" in saved
    assert "linear1.private_module.weight" not in saved
    assert list(loaded["hybrid"].remote_modules) == ["linear1"]
    assert "linear2.weight" in loaded["model"].state_dict()


def test_client_model_rejects_a_different_architecture(hybrid_bundle):
    with pytest.raises(HybridBundleError, match="does not match the saved state dict"):
        load_hybrid_client_model(hybrid_bundle["path"], make_mlp(hidden=6))