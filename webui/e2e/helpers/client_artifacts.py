"""Client-side helper for the P8.2 Playwright journey.

The browser is the zero-trust client console: it can exchange only ciphertexts. This
script supplies the two things that must happen on the side holding the private key:

``prepare``
    fetch ``/api/models/{task}/{ref}/client-specs``, generate the key pair locally,
    save the serialized **public** evaluation key, and encrypt N feature rows into
    per-row ciphertext payloads + the plaintext labels (for a local check).

``decrypt``
    decrypt the ciphertext response saved from the console and report labels/scores.

Both commands run under the repository venv (``env -u PYTHONPATH ./.venv/bin/python``)
because ``concrete.ml`` needs the pinned numpy/scikit-learn surface.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path


def _download_specs(api: str, task: str, ref: str, out: Path) -> Path:
    url = f"{api.rstrip('/')}/api/models/{task}/{ref}/client-specs"
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    specs_dir = out / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(specs_dir)
    return specs_dir


def _load_rows(
    csv_path: Path, features: list[str], rows: int, target: str | None
) -> tuple[object, list[object]]:
    import pandas as pd

    frame = pd.read_csv(csv_path)
    selected = frame[features].head(rows)
    labels = frame[target].head(rows).tolist() if target and target in frame.columns else []
    return selected, labels


def cmd_prepare(args: argparse.Namespace) -> dict:
    import numpy as np

    from hesurrogate.runtime.client import HEModelClient

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs_dir = _download_specs(args.api, args.task, args.ref, out)
    client = HEModelClient(specs_dir, key_dir=out / "keys")
    snapshot = client.health()
    client.generate_keys()
    evaluation_keys = client.evaluation_keys()
    key_path = out / "evaluation_key.ek"
    key_path.write_bytes(evaluation_keys)

    features = [name.strip() for name in args.features.split(",") if name.strip()]
    rows, labels = _load_rows(Path(args.csv), features, args.rows, args.target)
    request = client.prepare_request(rows)
    payload_files: list[str] = []
    for index, payload in enumerate(request.payloads):
        path = out / f"payload-{index}.bin"
        path.write_bytes(payload)
        payload_files.append(str(path))

    numeric = (int, float, np.integer)
    reference_labels = [
        int(value) if isinstance(value, numeric) else value for value in labels
    ]
    report = {
        "task_name": snapshot["task_name"],
        "model_version": snapshot["model_version"],
        "n_features": snapshot["n_features"],
        "task": snapshot["task"],
        "classes": snapshot["classes"],
        "n_rows": request.n_rows,
        "evaluation_key_bytes": len(evaluation_keys),
        "evaluation_key_path": str(key_path),
        "payload_bytes": [len(payload) for payload in request.payloads],
        "payload_paths": payload_files,
        "specs_dir": str(specs_dir),
        "keys_dir": str(out / "keys"),
        "reference_labels": reference_labels,
    }
    if args.result_json:
        Path(args.result_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def cmd_decrypt(args: argparse.Namespace) -> dict:
    from hesurrogate.runtime.client import HEModelClient

    client = HEModelClient(args.specs_dir, key_dir=args.keys_dir)
    # concrete's client loads key material lazily from the key cache only when keygen
    # is asked for; force=False reuses the existing key set (no new randomness).
    client.generate_keys()
    response = Path(args.result).read_bytes()
    values = client.decrypt(response, n_rows=args.n_rows)
    indices = values.argmax(axis=1)
    classes = client.classes if client.classes is not None else list(range(values.shape[1]))
    labels = [classes[int(index)] for index in indices]
    report = {
        "n_rows": int(values.shape[0]),
        "n_outputs": int(values.shape[1]),
        "labels": [int(label) if isinstance(label, (int, float)) else label for label in labels],
        "scores": [[round(float(entry), 4) for entry in row] for row in values],
    }
    if args.result_json:
        Path(args.result_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--api", required=True)
    prepare.add_argument("--task", required=True)
    prepare.add_argument("--ref", required=True)
    prepare.add_argument("--csv", required=True)
    prepare.add_argument("--features", required=True)
    prepare.add_argument("--target", default="y")
    prepare.add_argument("--rows", type=int, default=2)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--result-json", default=None)
    prepare.set_defaults(func=cmd_prepare)

    decrypt = sub.add_parser("decrypt")
    decrypt.add_argument("--specs-dir", required=True)
    decrypt.add_argument("--keys-dir", required=True)
    decrypt.add_argument("--result", required=True)
    decrypt.add_argument("--n-rows", type=int, required=True)
    decrypt.add_argument("--result-json", default=None)
    decrypt.set_defaults(func=cmd_decrypt)

    args = parser.parse_args()
    report = args.func(args)
    if not args.result_json:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
