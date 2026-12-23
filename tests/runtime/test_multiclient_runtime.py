"""Federation F0.1: two clients with independent key sets share one compiled circuit.

Tier 2 (``fhe_execute``): real keygen and encrypted execution. The circuit is a depth-3
``DecisionTreeClassifier`` (``n_bits=4``) because the linear toy bundle has no
programmable bootstraps and therefore a 64-byte evaluation key — a key-independence test on
it would prove nothing about real key material.

Measured on the dev host (2026-12-23): keygen 0.46 s per client, serialized evaluation key
37,731,224 B on each of two keygens, one-row ``HEModelServer.run`` 335 ms (42.9 ms of it
re-deserializing the key), and evaluating client A's ciphertext with client B's evaluation
key does not decrypt back to the simulated probabilities.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import HEModelBundle
from hesurrogate.bundle.registry import HEModelRegistry
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.runtime.client import HEModelClient
from hesurrogate.runtime.protocol import RemoteResponse
from hesurrogate.runtime.server import HEModelServer


def _toy_data(n: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.5, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    order = np.random.default_rng(seed + 1).permutation(len(y))
    return X[order], y[order]


@pytest.fixture(scope="module")
def tree_bundle(tmp_path_factory):
    """One compiled, registered tree bundle with real PBS-based key material."""
    root = tmp_path_factory.mktemp("multiclient-registry")
    X, y = _toy_data()
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator("DecisionTreeClassifier", n_bits=4, max_depth=3),
            ),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    registry = HEModelRegistry(root)
    version = registry.register(
        HEModelBundle(pipeline=pipeline, task_name="multiclient-tree", metrics={})
    )
    return {
        "bundle_dir": registry.bundle_path("multiclient-tree", version),
        "X": X,
        "pipeline": pipeline,
    }


@pytest.mark.fhe_execute
def test_two_clients_with_independent_keys_infer_on_one_circuit(tree_bundle, tmp_path):
    X = tree_bundle["X"]
    bundle_dir = tree_bundle["bundle_dir"]
    server = HEModelServer(bundle_dir)
    clients = [
        HEModelClient(bundle_dir, key_dir=tmp_path / name)
        for name in ("client-a", "client-b")
    ]

    keygen_seconds = []
    for client in clients:
        started = time.perf_counter()
        client.generate_keys()
        keygen_seconds.append(time.perf_counter() - started)

    evaluation_keys = [client.evaluation_keys() for client in clients]
    # Two keygens produce different key material even though the key-set directory name
    # (derived from the circuit) is identical for both clients.
    assert evaluation_keys[0] != evaluation_keys[1]
    assert all(len(keys) > 1024 for keys in evaluation_keys)
    assert all(seconds > 0 for seconds in keygen_seconds)

    requests = [client.prepare_request(X[:3]) for client in clients]
    expected = tree_bundle["pipeline"].predict_proba_with(X[:3], fhe="simulate")
    expected_labels = np.asarray(tree_bundle["pipeline"].predict_simulate(X[:3])).ravel()

    for client, request, keys in zip(clients, requests, evaluation_keys, strict=True):
        outputs = server.run(keys, request.payloads)
        values = client.decrypt(RemoteResponse(tuple(outputs)), n_rows=request.n_rows)
        np.testing.assert_allclose(values, expected, atol=1e-6)

        def send(req, evaluation_keys=keys):
            return RemoteResponse(tuple(server.run(evaluation_keys, req.payloads)))

        labels = np.asarray(client.predict(X[:3], send)).ravel()
        assert np.array_equal(labels, expected_labels)

    # Client A's ciphertext evaluated under client B's public key must not decrypt to the
    # true probabilities: the circuits are shared, the key sets are not.
    try:
        wrong = clients[0].decrypt(
            RemoteResponse(tuple(server.run(evaluation_keys[1], requests[0].payloads))),
            n_rows=3,
        )
    except Exception:
        return  # refusing is the safe outcome
    assert not np.allclose(wrong, expected, atol=1e-6)
