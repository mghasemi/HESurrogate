"""Measure the multi-dataset cohort EDA endpoints and write ``benchmarks/api_cohort.json``.

What this records (one run on this host, fixed seed, no cherry-picking):

* compare endpoint latency for two partitions (marginal-only) and three partitions
  (with the joint + support blocks enabled, 100 permutations);
* linkage discovery and exact-join latency on a parent/child pair;
* cohort report exports: Markdown, ZIP (LaTeX source + figures + payload JSON) and
  PDF when LuaLaTeX is on PATH;
* payload sizes and the main result counters that make the timings interpretable.

Run from the repository root as a file:
``env -u PYTHONPATH ./.venv/bin/python benchmarks/api_cohort.py``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Run from the repository root: the control plane is a host application, not a package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("HESURROGATE_API_HOME", tempfile.mkdtemp(prefix="hesurrogate-cohort-bench-"))

from starlette.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / "api_cohort.json"


def _timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return round((time.perf_counter() - started) * 1000.0, 1), value


def _frame(n: int, *, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(5.0, 2.0, n),
            "x3": rng.normal(-2.0, 0.5, n),
            "cat": rng.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2]),
            "y": rng.integers(0, 2, size=n),
        }
    )


def _upload(client: TestClient, task: str, name: str, frame: pd.DataFrame, target=None):
    response = client.post(
        f"/api/datasets/{task}/partitions",
        files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
        data={"name": name, **({"target": target} if target else {})},
    )
    assert response.status_code == 201, response.text


def run_flow() -> dict:
    client = TestClient(create_app(mount_runtime=False))
    task = "bench-cohort"
    n = 500
    train = _frame(n)
    drifted = train.copy()
    drifted["x1"] = drifted["x1"] + 0.6
    drifted.loc[drifted["cat"] == "c", "cat"] = "unseen"
    test = train.copy()
    for name, frame in (("train", train), ("drifted", drifted), ("test", test)):
        _upload(client, task, name, frame, target="y" if name == "train" else None)

    parent = pd.DataFrame(
        {
            "id": list(range(n)),
            "status": ["ok"] * n,
            "x": np.arange(n, dtype=float),
            "y": [index % 2 for index in range(n)],
        }
    )
    child = pd.DataFrame(
        {
            "id": list(range(300)),
            "status": ["ok"] * 200 + ["bad"] * 100,
            "weight": np.arange(300, dtype=float),
        }
    )
    _upload(client, task, "parent", parent)
    _upload(client, task, "child", child)

    measurements: dict = {
        "rows_per_partition": n,
        "features": ["x1", "x2", "x3", "cat"],
        "seed": 0,
        "n_permutations_joint": 100,
    }

    compare_2_ms, compare_2 = _timed(
        client.post,
        f"/api/datasets/{task}/compare",
        json={"datasets": ["train", "drifted"], "seed": 0},
    )
    assert compare_2.status_code == 200, compare_2.text
    compare_2_body = compare_2.json()
    measurements["compare_2_marginal_ms"] = compare_2_ms
    measurements["compare_2_family_size"] = compare_2_body["marginal"]["family_size"]
    measurements["compare_2_flags"] = len(compare_2_body["marginal"]["flags"])
    measurements["compare_2_payload_bytes"] = len(compare_2.content)

    compare_3_ms, compare_3 = _timed(
        client.post,
        f"/api/datasets/{task}/compare",
        json={
            "datasets": ["train", "drifted", "test"],
            "seed": 0,
            "include_joint": True,
            "include_support": True,
            "n_permutations": 100,
        },
    )
    assert compare_3.status_code == 200, compare_3.text
    compare_3_body = compare_3.json()
    measurements["compare_3_joint_support_ms"] = compare_3_ms
    measurements["compare_3_family_size"] = compare_3_body["marginal"]["family_size"]
    measurements["compare_3_flagged_pairs"] = len(compare_3_body["marginal"]["flags"])
    measurements["compare_3_pairwise_pairs"] = len(compare_3_body["marginal"]["pairwise"]["pairs"])
    measurements["compare_3_support_entries"] = len(compare_3_body["support"]["support"])
    measurements["compare_3_payload_bytes"] = len(compare_3.content)

    discover_ms, discovered = _timed(
        client.post,
        f"/api/datasets/{task}/linkage",
        json={"left": "parent", "right": "child", "mode": "discover"},
    )
    assert discovered.status_code == 200, discovered.text
    measurements["linkage_discover_ms"] = discover_ms
    measurements["linkage_discover_payload_bytes"] = len(discovered.content)
    measurements["linkage_dependencies"] = len(discovered.json()["keys"]["inclusion_dependencies"])

    exact_ms, exact = _timed(
        client.post,
        f"/api/datasets/{task}/linkage",
        json={
            "left": "parent",
            "right": "child",
            "mode": "exact",
            "left_key": "id",
            "right_key": "id",
            "max_examples": 5,
            "selection_bias_bootstrap": 50,
            "seed": 0,
        },
    )
    assert exact.status_code == 200, exact.text
    exact_body = exact.json()
    measurements["linkage_exact_ms"] = exact_ms
    measurements["linkage_exact_payload_bytes"] = len(exact.content)
    measurements["linkage_joined_rows"] = exact_body["join"]["joined_rows"]
    measurements["linkage_conflict_status"] = next(
        row["conflict_rows"]
        for row in exact_body["join"]["conflict_matrix"]
        if row["column"] == "status"
    )

    report_params = {
        "datasets": "train,drifted",
        "seed": 0,
        "include_joint": "true",
        "n_permutations": 60,
        "left": "parent",
        "right": "child",
        "left_key": "id",
        "right_key": "id",
    }
    markdown_ms, markdown = _timed(
        client.get, f"/api/datasets/{task}/cohort-report", params=report_params
    )
    assert markdown.status_code == 200, markdown.text
    measurements["report_markdown_ms"] = markdown_ms
    measurements["report_markdown_chars"] = len(markdown.text)

    zip_ms, archive = _timed(
        client.get,
        f"/api/datasets/{task}/cohort-report",
        params={**report_params, "fmt": "zip"},
    )
    assert archive.status_code == 200, archive.text
    measurements["report_zip_ms"] = zip_ms
    measurements["report_zip_bytes"] = len(archive.content)

    try:
        pdf_ms, pdf = _timed(
            client.get,
            f"/api/datasets/{task}/cohort-report",
            params={**report_params, "fmt": "pdf"},
        )
    except Exception as error:  # pragma: no cover - LuaLaTeX is optional
        measurements["report_pdf_available"] = False
        measurements["report_pdf_reason"] = str(error)
    else:
        measurements["report_pdf_available"] = pdf.status_code == 200
        measurements["report_pdf_status"] = pdf.status_code
        measurements["report_pdf_ms"] = pdf_ms if pdf.status_code == 200 else None
        measurements["report_pdf_bytes"] = len(pdf.content) if pdf.status_code == 200 else None

    measurements["environment"] = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "platform": sys.platform,
    }
    return measurements


if __name__ == "__main__":
    result = run_flow()
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"\nwritten to {OUTPUT}")
