"""P6.2b.2 measurement run: hybrid keygen, key upload, encrypted inference over HTTP.

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p6b_hybrid_serving.py
"""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import uvicorn

from hesurrogate.adapters.hybrid import HybridSplitPipeline
from hesurrogate.bundle.hybrid_bundle import HybridHEBundle, verify_hybrid_bundle
from hesurrogate.runtime.client.hybrid import load_hybrid_client
from hesurrogate.runtime.server.hybrid import KeyPolicy, create_hybrid_app

HERE = Path(__file__).resolve().parent
SEED = 0


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(8, 2)

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 6)


@contextmanager
def serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("runtime did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def main() -> int:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(40, 4))
    pipeline = HybridSplitPipeline(MLP().eval(), ["linear1"], model_name="mlp", task="classifier")
    _, compile_seconds = timed(pipeline.compile, X[:1], n_bits=4)
    expected_simulated = np.asarray(pipeline.predict_simulate(X[:3]))

    root = Path(tempfile.mkdtemp(prefix="p6b-serve-"))
    bundle_path = root / "mlp.hybridbundle"
    bundle = HybridHEBundle(pipeline=pipeline, task_name="hybrid-toy")
    _, save_seconds = timed(bundle.save, bundle_path)
    verdict = verify_hybrid_bundle(bundle_path)
    files = {
        str(path.relative_to(bundle_path)): path.stat().st_size
        for path in sorted(bundle_path.rglob("*"))
        if path.is_file()
    }

    app = create_hybrid_app(
        bundle_path, key_root=root / "keys", policy=KeyPolicy(ttl_seconds=300.0)
    )
    results = {
        "host": {
            "python": __import__("sys").version.split()[0],
            "torch": torch.__version__,
            "rows": int(len(X)),
            "features": 4,
            "seed": SEED,
        },
        "bundle": {"compile_s": compile_seconds, "save_s": save_seconds, "bytes": files},
        "verify": {"target": verdict["target"], "artifacts": len(verdict["artifacts"])},
    }

    with serve(app) as address:
        client = load_hybrid_client(
            bundle_path,
            MLP().eval(),
            server_remote_address=address,
            path_to_clients=root / "client-cache",
            path_to_keys=root / "client-keys",
        )
        _, init_seconds = timed(client.init_remote)
        module = next(iter(client.hybrid.remote_modules.values()))
        key_bytes = sum(
            path.stat().st_size for path in (root / "client-keys").rglob("*") if path.is_file()
        )
        client_spec_bytes = sum(
            path.stat().st_size for path in (root / "client-cache").rglob("*.zip")
        )

        ciphertexts = []
        encrypt_seconds = []
        for row in range(10):
            shape = "(1, 4)"
            _, client_impl = module.clients[shape]
            payload, seconds = timed(
                client_impl.quantize_encrypt_serialize, X[row : row + 1]
            )
            ciphertexts.append(payload)
            encrypt_seconds.append(seconds)

        compute_seconds = []
        responses = []
        uid = module.clients["(1, 4)"][0]
        # Drop the first two calls: they pay the key-file read and circuit load.
        warmup = 2
        for index, payload in enumerate(ciphertexts):
            response, seconds = timed(
                app.state.hybrid_runtime.compute,
                payload,
                uid,
                "mlp",
                "linear1",
                "(1, 4)",
            )
            responses.append(response)
            if index >= warmup:
                compute_seconds.append(seconds)

        decrypt_seconds = []
        for response in responses:
            _, seconds = timed(client_impl.deserialize_decrypt_dequantize, response)
            decrypt_seconds.append(seconds)

        _, execute_seconds = timed(client.forward, X[:10], fhe="execute")
        encrypted = client.forward(X[:10], fhe="execute")

    results["serving"] = {
        "init_client_s": init_seconds,
        "keygen_key_bytes": key_bytes,
        "client_spec_bytes": client_spec_bytes,
        "encrypt_s_per_row": round(float(np.mean(encrypt_seconds)), 6),
        "server_compute_s_per_row": round(float(np.mean(compute_seconds)), 6),
        "decrypt_s_per_row": round(float(np.mean(decrypt_seconds)), 6),
        "end_to_end_10_rows_s": execute_seconds,
        "ciphertext_bytes_per_row": [len(payload) for payload in ciphertexts],
        "response_bytes_per_row": [len(response) for response in responses],
        "decisions_match_simulate": bool(
            np.array_equal(np.asarray(np.argmax(encrypted, axis=1))[:3], expected_simulated)
        ),
    }

    output = HERE / "p6b_hybrid_serving.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())