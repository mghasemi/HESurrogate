"""Hybrid client: what a bundle-loaded client owns, and what needs the runtime."""

from __future__ import annotations

import pytest

from hesurrogate.bundle.hybrid_bundle import HybridBundleError
from hesurrogate.runtime.client.hybrid import HybridClientError, load_hybrid_client
from tests.hybrid.conftest import make_mlp


def _client(bundle, tmp_path, address=None):
    return load_hybrid_client(
        bundle["path"],
        make_mlp(),
        server_remote_address=address,
        path_to_clients=tmp_path / "clients",
        path_to_keys=tmp_path / "keys",
    )


def test_loaded_client_owns_only_the_non_remote_weights(hybrid_bundle, tmp_path):
    client = _client(hybrid_bundle, tmp_path)
    keys = set(client.model.state_dict())
    assert "linear2.weight" in keys and "linear2.bias" in keys
    assert "linear1.weight" not in keys  # remote segments' weights are server-side
    assert list(client.hybrid.remote_modules) == ["linear1"]
    assert client.modules == ["linear1"]


def test_full_forward_needs_the_runtime(hybrid_bundle, tmp_path):
    client = _client(hybrid_bundle, tmp_path)
    with pytest.raises(HybridClientError, match="server_remote_address"):
        client.forward(hybrid_bundle["X"])


def test_unreachable_runtime_surfaces_concretes_reason(hybrid_bundle, tmp_path):
    client = _client(hybrid_bundle, tmp_path, address="http://127.0.0.1:9")
    with pytest.raises(HybridClientError, match="initialisation failed"):
        client.forward(hybrid_bundle["X"])


def test_caches_must_live_outside_the_bundle(hybrid_bundle):
    with pytest.raises(HybridBundleError, match="outside the bundle"):
        load_hybrid_client(
            hybrid_bundle["path"],
            make_mlp(),
            path_to_clients=hybrid_bundle["path"] / "clients",
            path_to_keys=hybrid_bundle["path"].parent / "keys",
        )


def test_unknown_mode_is_rejected(hybrid_bundle, tmp_path):
    client = _client(hybrid_bundle, tmp_path)
    with pytest.raises(HybridClientError, match="fhe must be"):
        client.forward(hybrid_bundle["X"], fhe="plaintext")
