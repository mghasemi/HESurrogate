"""Federation benchmark (F5.4 serving; F6.5 aggregation, DP, compile+predict).

    env -u PYTHONPATH ./.venv/bin/python benchmarks/p9_federation.py

Writes ``p9_federation.json`` and ``p9_federation.md`` (the Markdown is regenerated from the
JSON). Measures aggregation time by strategy, DP overhead, compile/keygen/predict cost of an
aggregated model, two independent clients on one served circuit (keygen, evaluation-key
bytes, per-row encrypt / HTTP round-trip / decrypt), the server-side evaluation-key
deserialization cost versus a cached-key run, and records refused configurations as failed
rows with their error. All numbers are measured on this host.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Settings resolve HESURROGATE_API_HOME at import time; keep the run out of ./var.
os.environ.setdefault("HESURROGATE_API_HOME", tempfile.mkdtemp(prefix="p9-federation-api-"))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from api.config import settings  # noqa: E402
from api.main import create_app  # noqa: E402
from hesurrogate.adapters.catalog import get_fhe_estimator  # noqa: E402
from hesurrogate.bundle.he_bundle import HEModelBundle  # noqa: E402
from hesurrogate.bundle.registry import HEModelRegistry  # noqa: E402
from hesurrogate.core.split import SplitFHEPipeline  # noqa: E402
from hesurrogate.federation import (  # noqa: E402
    FederatedAggregator,
    card_to_fhe_estimator,
    dp_label,
    export_model_card,
)
from hesurrogate.runtime.client import HEModelClient  # noqa: E402
from hesurrogate.runtime.server import HEModelServer  # noqa: E402
from hesurrogate.runtime.server.server import deserialize_evaluation_keys  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 0
ROWS_PER_CLIENT = 2
FEATURES = ["f0", "f1", "f2", "f3"]
DTYPES = ["float64"] * 4
DP_BLOCK = {
    "enabled": True,
    "epsilon": 1.0,
    "delta": 1e-5,
    "clip_norm": 1.0,
    "seed": 0,
}
KNOWN_FAILURES = (
    ("forest_union_dp", "forest_union", "tree", None, DP_BLOCK),
    ("mean_tree_cards", "mean", "tree", None, None),
    ("sample_weighted_linear_no_weights", "sample_weighted", "linear", None, None),
)


def data(n: int = 40):
    rng = np.random.default_rng(SEED)
    X = np.vstack([rng.normal(0.0, 1.0, (n, 4)), rng.normal(2.5, 1.0, (n, 4))])
    y = np.array([0] * n + [1] * n)
    order = np.random.default_rng(SEED + 1).permutation(len(y))
    return X[order], y[order]


def timed(function, *args, **kwargs):
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round(time.perf_counter() - started, 6)


def party_cards(X, y) -> tuple[dict[str, list], dict[str, list]]:
    """Two party model cards per family (linear and tree) from disjoint row halves."""
    linear: list = []
    tree: list = []
    half = len(y) // 2
    for index, party in enumerate(("party-a", "party-b")):
        rows = slice(index * half, (index + 1) * half)
        linear_model = LogisticRegression(max_iter=500, random_state=SEED).fit(X[rows], y[rows])
        tree_model = DecisionTreeClassifier(max_depth=2, random_state=SEED + index).fit(
            X[rows], y[rows]
        )
        linear.append(
            export_model_card(
                linear_model,
                feature_names=FEATURES,
                dtypes=DTYPES,
                party_id=party,
                created_at="2026-12-23T00:00:00Z",
            )
        )
        tree.append(
            export_model_card(
                tree_model,
                feature_names=FEATURES,
                dtypes=DTYPES,
                party_id=party,
                created_at="2026-12-23T00:00:00Z",
            )
        )
    return {"linear": linear, "tree": tree}


def summarise_dp(block) -> dict | None:
    if not isinstance(block, dict):
        return None
    check = block.get("check") if isinstance(block.get("check"), dict) else {}
    return {
        "epsilon": block.get("epsilon"),
        "delta": block.get("delta"),
        "clip_norm": block.get("clip_norm"),
        "sensitivity": block.get("sensitivity"),
        "sigma": block.get("sigma"),
        "achieved_epsilon": check.get("achieved_epsilon"),
        "delta_at_sigma": check.get("delta"),
        "delta_le_requested": check.get("delta_le_requested"),
        "mechanism": block.get("mechanism"),
        "accountant": block.get("accountant"),
    }


def aggregation_section(X, y) -> dict:
    cards = party_cards(X, y)
    rows: list[dict] = []
    failures: list[dict] = []
    success_cards: dict[str, object] = {}

    def attempt(
        name: str,
        strategy: str,
        family: str,
        weights: dict[str, float] | None = None,
        dp: dict | None = None,
    ) -> None:
        row: dict = {
            "name": name,
            "strategy": strategy,
            "family": family,
            "weights": weights,
            "dp_requested": bool(dp and dp.get("enabled")),
        }
        started = time.perf_counter()
        try:
            aggregator = FederatedAggregator(
                cards[family], strategy=strategy, weights=weights, dp=dp
            )
            result = aggregator.aggregate()
        except Exception as error:  # recorded as a failed row, never swallowed silently
            row["status"] = "failed"
            row["error_type"] = type(error).__name__
            row["error"] = str(error)
            row["aggregation_s"] = round(time.perf_counter() - started, 6)
            failures.append(row)
            return
        row.update(
            {
                "status": "ok",
                "aggregation_s": round(time.perf_counter() - started, 6),
                "n_parties": len(result.party_ids),
                "party_ids": result.party_ids,
                "weights_used": result.weights,
                "schema_sha256": result.schema_sha256,
                "dp": summarise_dp(result.dp),
                "dp_label": dp_label(result.dp),
                "parameter_values": int(
                    sum(np.asarray(value).size for value in result.card.arrays.values())
                ),
            }
        )
        rows.append(row)
        success_cards[name] = result

    attempt("mean_linear", "mean", "linear")
    attempt(
        "sample_weighted_linear",
        "sample_weighted",
        "linear",
        weights={"party-a": 1.0, "party-b": 3.0},
    )
    attempt("forest_union", "forest_union", "tree")
    attempt("mean_linear_dp", "mean", "linear", dp=DP_BLOCK)
    for name, strategy, family, weights, dp in KNOWN_FAILURES:
        attempt(name, strategy, family, weights=weights, dp=dp)

    mean_row = next(row for row in rows if row["name"] == "mean_linear")
    dp_row = next(row for row in rows if row["name"] == "mean_linear_dp")
    dp_overhead = {
        "mean_s": mean_row["aggregation_s"],
        "mean_dp_s": dp_row["aggregation_s"],
        "overhead_s": round(dp_row["aggregation_s"] - mean_row["aggregation_s"], 6),
        "ratio": (
            round(dp_row["aggregation_s"] / mean_row["aggregation_s"], 6)
            if mean_row["aggregation_s"] > 0
            else None
        ),
    }

    compiled: dict = {"name": "compiled_mean_linear", "status": "pending"}
    try:
        mean_card = success_cards["mean_linear"].card
        estimator = card_to_fhe_estimator(mean_card, X, n_bits=4)
        pipeline = SplitFHEPipeline([("estimator", estimator)])
        # Identity preprocessor, same fitted-schema attributes the API draft sets (F2).
        pipeline._validate_boundary()
        pipeline.client_feature_names_ = np.asarray(mean_card.feature_names, dtype=object)
        pipeline.n_features_client_ = int(X.shape[1])
        pipeline.n_features_transformed_ = int(X.shape[1])
        pipeline.fhe_inputset_summary_ = {
            "min": X.min(axis=0).tolist(),
            "max": X.max(axis=0).tolist(),
            "n_rows": int(X.shape[0]),
        }
        pipeline.fhe_circuit_ = None
        pipeline.calibration_fingerprint_ = None
        _, compile_s = timed(pipeline.compile, X)
        _, keygen_s = timed(pipeline.fhe_circuit_.keygen)
        probe = X[:2]
        simulated, simulate_s = timed(pipeline.predict_simulate, probe)
        encrypted, execute_s = timed(pipeline.predict, probe[:1], fhe="execute")
        compiled = {
            "name": "compiled_mean_linear",
            "status": "ok",
            "n_bits": 4,
            "compile_s": compile_s,
            "keygen_s": keygen_s,
            "simulate_2_rows_s": simulate_s,
            "execute_1_row_s": execute_s,
            "programmable_bootstrap_count": int(
                getattr(pipeline.fhe_circuit_, "programmable_bootstrap_count", 0)
            ),
            "max_bit_width": int(pipeline.fhe_circuit_.graph.maximum_integer_bit_width()),
            "simulate_labels": [int(value) for value in np.asarray(simulated).ravel()],
            "execute_labels": [int(value) for value in np.asarray(encrypted).ravel()],
            "labels_agree": bool(
                np.array_equal(
                    np.asarray(simulated).ravel()[:1], np.asarray(encrypted).ravel()
                )
            ),
        }
    except Exception as error:
        compiled = {
            "name": "compiled_mean_linear",
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }

    return {
        "cards": {
            family: [
                {
                    "party_id": card.party_id,
                    "family": card.family,
                    "array_bytes": int(sum(np.asarray(v).nbytes for v in card.arrays.values())),
                }
                for card in family_cards
            ]
            for family, family_cards in cards.items()
        },
        "rows": rows,
        "failures": failures,
        "dp_overhead": dp_overhead,
        "compiled": compiled,
    }


def _fmt(value, digits: int = 4) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and value.is_integer() and abs(value) >= 1000:
            return f"{int(value):,}"
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    return "—" if value is None else str(value)


def render_markdown(results: dict) -> str:
    lines = [
        "# Federation benchmark (F6.5)",
        "",
        "Regenerated from `benchmarks/p9_federation.json` by "
        "`benchmarks/p9_federation.py`; all numbers are measured on this host.",
        "",
        f"- Python {results['host']['python']}, numpy {results['host']['numpy']}, "
        f"seed {results['host']['seed']}, {results['host']['features']} features, "
        f"{results['host']['rows_per_client']} rows per client",
        "",
        "## Aggregation by strategy",
        "",
        "| Configuration | Strategy | Family | Status | Time (s) | Parties | DP |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    aggregation = results.get("aggregation", {})
    for row in aggregation.get("rows", []):
        lines.append(
            f"| {row['name']} | {row['strategy']} | {row['family']} | ok | "
            f"{_fmt(row['aggregation_s'], 6)} | {row['n_parties']} | {row['dp_label']} |"
        )
    for row in aggregation.get("failures", []):
        lines.append(
            f"| {row['name']} | {row['strategy']} | {row['family']} | failed | "
            f"{_fmt(row['aggregation_s'], 6)} | — | {row['error_type']}: {row['error']} |"
        )
    overhead = aggregation.get("dp_overhead")
    if overhead:
        lines += [
            "",
            "## DP overhead",
            "",
            "| Quantity | Value |",
            "| :--- | ---: |",
            f"| non-DP mean (s) | {_fmt(overhead['mean_s'], 6)} |",
            f"| DP mean (s) | {_fmt(overhead['mean_dp_s'], 6)} |",
            f"| overhead (s) | {_fmt(overhead['overhead_s'], 6)} |",
            f"| ratio | {_fmt(overhead['ratio'], 3)} |",
        ]
        dp_row = next(
            (row for row in aggregation.get("rows", []) if row["name"] == "mean_linear_dp"),
            None,
        )
        if dp_row and dp_row.get("dp"):
            dp = dp_row["dp"]
            lines += [
                "",
                f"DP block: `ε={dp['epsilon']}, δ={dp['delta']}, clip={dp['clip_norm']}`, "
                f"sensitivity {dp['sensitivity']}, σ={_fmt(dp['sigma'], 4)}, "
                f"achieved ε={_fmt(dp['achieved_epsilon'], 4)}, "
                f"δ(σ)≤δ: {dp['delta_le_requested']}.",
            ]
    compiled = aggregation.get("compiled")
    if compiled:
        lines += [
            "",
            "## Compile + predict cost (aggregated mean linear model)",
            "",
            "| Quantity | Value |",
            "| :--- | ---: |",
        ]
        if compiled.get("status") == "ok":
            lines += [
                f"| compile (s) | {_fmt(compiled['compile_s'], 4)} |",
                f"| keygen (s) | {_fmt(compiled['keygen_s'], 4)} |",
                f"| simulate 2 rows (s) | {_fmt(compiled['simulate_2_rows_s'], 6)} |",
                f"| execute 1 row (s) | {_fmt(compiled['execute_1_row_s'], 4)} |",
                f"| PBS / max bit-width | {compiled['programmable_bootstrap_count']} / "
                f"{compiled['max_bit_width']} |",
                f"| simulate vs execute labels agree | {compiled['labels_agree']} |",
            ]
        else:
            lines.append(
                f"| status | failed: {compiled.get('error_type')}: {compiled.get('error')} |"
            )
    bundle = results.get("bundle", {})
    lines += [
        "",
        "## Serving bundle (two independent clients)",
        "",
        "| Quantity | Value |",
        "| :--- | ---: |",
        f"| compile / register (s) | {_fmt(bundle.get('compile_s'), 4)} / "
        f"{_fmt(bundle.get('register_s'), 4)} |",
        f"| PBS count | {bundle.get('programmable_bootstrap_count')} |",
        "| bundle bytes (client.zip / preprocessor / quantized / server.zip) | "
        + " / ".join(
            str(bundle.get("bytes", {}).get(name))
            for name in ("client.zip", "preprocessor.joblib", "quantized_model.joblib",
                         "server.zip")
        )
        + " |",
    ]
    for client in results.get("clients", []):
        lines += [
            f"| {client['name']} keygen (s) | {_fmt(client['keygen_s'], 4)} |",
            f"| {client['name']} evaluation-key bytes | {_fmt(client['evaluation_key_bytes'])} |",
            f"| {client['name']} encrypt per row (s) | "
            + ", ".join(_fmt(value, 4) for value in client["encrypt_s_per_row"])
            + " |",
            f"| {client['name']} HTTP round-trip per row (s) | "
            + ", ".join(_fmt(value, 4) for value in client["http_roundtrip_s_per_row"])
            + " |",
            f"| {client['name']} decrypt per row (s) | "
            + ", ".join(_fmt(value, 4) for value in client["decrypt_s_per_row"])
            + " |",
            f"| {client['name']} labels vs simulate | "
            f"{client['labels_match_simulate']} ({client['labels']}) |",
        ]
    key_load = results.get("key_load", {})
    if key_load:
        lines += [
            "",
            "## Evaluation-key load (F5.3 cache)",
            "",
            "| Quantity | Value |",
            "| :--- | ---: |",
            f"| deserialize median (s) | {_fmt(key_load.get('deserialize_s_median'), 4)} |",
            f"| server.run first (miss) (s) | {_fmt(key_load.get('server_run_first_s'), 4)} |",
            f"| server.run cached (s) | {_fmt(key_load.get('server_run_cached_s'), 4)} |",
            f"| cached/first ratio | {_fmt(key_load.get('cached_vs_first_ratio'), 3)} |",
            f"| cache stats | `{json.dumps(key_load.get('cache_stats', {}), sort_keys=True)}` |",
            "",
            "The first request also loads/warms the runtime, so the standalone deserialize "
            "median is the key-parse share to quote.",
        ]
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    X, y = data()
    results: dict = {
        "host": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "rows_per_client": ROWS_PER_CLIENT,
            "features": int(X.shape[1]),
            "seed": SEED,
        },
        "aggregation": aggregation_section(X, y),
        "bundle": {},
        "clients": [],
        "key_load": {},
    }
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
    ).fit(X, y)
    _, compile_seconds = timed(pipeline.compile, X)
    registry = HEModelRegistry(settings.registry_dir)
    version, register_seconds = timed(
        registry.register,
        HEModelBundle(pipeline=pipeline, task_name="p9-federation"),
    )
    task = "p9-federation"
    bundle_dir = registry.bundle_path(task, version)
    results["bundle"] = {
        "task": task,
        "version": version,
        "compile_s": compile_seconds,
        "register_s": register_seconds,
        "bytes": {
            name: (bundle_dir / name).stat().st_size
            for name in ("client.zip", "server.zip", "preprocessor.joblib",
                         "quantized_model.joblib")
        },
        "programmable_bootstrap_count": int(
            getattr(pipeline.fhe_circuit_, "programmable_bootstrap_count", 0)
        ),
    }

    http = TestClient(create_app(mount_runtime=False))
    specs_response = http.get(f"/api/models/{task}/{version}/client-specs")
    assert specs_response.status_code == 200, specs_response.text
    specs_dir = Path(tempfile.mkdtemp(prefix="p9-federation-specs-")) / "specs"
    with zipfile.ZipFile(io.BytesIO(specs_response.content)) as archive:
        archive.extractall(specs_dir)
    rows = X[:ROWS_PER_CLIENT]
    simulated_labels = np.asarray(pipeline.predict_simulate(rows)).ravel()

    client_keys = []
    sample_requests = []
    for name in ("client-a", "client-b"):
        key_root = Path(tempfile.mkdtemp(prefix=f"{name}-")) / "keys"
        client = HEModelClient(specs_dir, key_dir=key_root)
        _, keygen_seconds = timed(client.generate_keys)
        serialized_keys = client.evaluation_keys()
        upload_response = http.post(
            f"/api/keys/{task}/{version}",
            content=serialized_keys,
            headers={"content-type": "application/octet-stream"},
        )
        assert upload_response.status_code == 201, upload_response.text
        key_uid = upload_response.json()["key_uid"]
        client_keys.append(serialized_keys)

        encrypt_s: list[float] = []
        http_s: list[float] = []
        decrypt_s: list[float] = []
        labels: list[int] = []
        for index in range(ROWS_PER_CLIENT):
            request, encrypt_elapsed = timed(client.prepare_request, rows[index : index + 1])
            if index == 0:
                sample_requests.append(request)

            def post(request=request, index=index, key_uid=key_uid):
                return http.post(
                    f"/api/inference/{task}/{version}/predict-fhe",
                    files=[
                        ("payloads", (f"row-{j}.bin", payload, "application/octet-stream"))
                        for j, payload in enumerate(request.payloads)
                    ],
                    headers={"X-Key-UID": key_uid},
                )

            response, http_elapsed = timed(post)
            assert response.status_code == 200, response.text
            values, decrypt_elapsed = timed(
                client.decrypt, response.content, n_rows=request.n_rows
            )
            encrypt_s.append(encrypt_elapsed)
            http_s.append(http_elapsed)
            decrypt_s.append(decrypt_elapsed)
            labels.append(int(np.argmax(values[0])))
        results["clients"].append(
            {
                "name": name,
                "key_uid": key_uid,
                "keygen_s": keygen_seconds,
                "evaluation_key_bytes": len(serialized_keys),
                "encrypt_s_per_row": encrypt_s,
                "http_roundtrip_s_per_row": http_s,
                "decrypt_s_per_row": decrypt_s,
                "labels": labels,
                "labels_match_simulate": bool(
                    np.array_equal(np.asarray(labels), simulated_labels)
                ),
            }
        )

    # Key deserialization cost vs a cached-key server run (F5.3 evidence).
    parse_times = [
        timed(deserialize_evaluation_keys, client_keys[0])[1] for _ in range(3)
    ]
    direct_server = HEModelServer(bundle_dir)
    direct_server._load()
    probe = sample_requests[0]
    outputs_first, first_run_s = timed(
        direct_server.run, client_keys[0], probe.payloads
    )
    outputs_cached, cached_run_s = timed(
        direct_server.run, client_keys[0], probe.payloads
    )
    results["key_load"] = {
        "deserialize_s_median": sorted(parse_times)[1],
        "deserialize_s_runs": parse_times,
        "server_run_first_s": first_run_s,
        "server_run_cached_s": cached_run_s,
        "rows": len(probe.payloads),
        "cached_vs_first_ratio": (
            round(cached_run_s / first_run_s, 6) if first_run_s > 0 else None
        ),
        "outputs_agree": bool(outputs_first == outputs_cached),
        "cache_stats": direct_server.eval_key_cache_stats(),
    }
    output = HERE / "p9_federation.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    markdown_path = HERE / "p9_federation.md"
    markdown_path.write_text(render_markdown(results), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))
    print(f"\nwrote {output} and {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
