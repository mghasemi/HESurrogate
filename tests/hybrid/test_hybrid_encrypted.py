"""End-to-end hybrid encrypted inference over HTTP (two keygens).

Marked ``fhe_execute`` (Tier 2): it generates real keys and runs real circuits.
"""

from __future__ import annotations

import socket
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest
import uvicorn

from hesurrogate.runtime.client.hybrid import load_hybrid_client
from hesurrogate.runtime.server.hybrid import KeyPolicy, create_hybrid_app
from tests.hybrid.conftest import make_mlp

pytestmark = pytest.mark.fhe_execute


@contextmanager
def _serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("hybrid runtime did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def _execute(bundle, key_dir, address, rows):
    client = load_hybrid_client(
        bundle["path"],
        make_mlp(),
        server_remote_address=address,
        path_to_clients=key_dir / "clients",
        path_to_keys=key_dir / "keys",
    )
    return client, client.forward(rows, fhe="execute")


def test_hybrid_encrypted_roundtrip_matches_simulated_decisions(hybrid_bundle, tmp_path):
    rows = hybrid_bundle["X"][:3]
    app = create_hybrid_app(
        hybrid_bundle["path"],
        key_root=tmp_path / "server-keys",
        policy=KeyPolicy(ttl_seconds=300.0),
    )
    with _serve(app) as address:
        first_client, first = _execute(hybrid_bundle, tmp_path / "run1", address, rows)
        # A second client with its own key directory forces a second keygen.
        second_client, second = _execute(hybrid_bundle, tmp_path / "run2", address, rows)

    assert first.shape == (3, 2)
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(np.argmax(first, axis=1), np.argmax(second, axis=1))
    np.testing.assert_array_equal(
        np.argmax(first, axis=1), hybrid_bundle["expected_simulated"][:3]
    )
    assert first_client.model_version == "v1"
    assert second_client.modules == ["linear1"]
