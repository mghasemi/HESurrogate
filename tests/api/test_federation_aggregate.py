"""F2.3: federation aggregation drafts, compile hand-off and bundle provenance."""

from __future__ import annotations

import json
import time
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from starlette.testclient import TestClient

from api.config import settings
from api.main import create_app
from hesurrogate.bundle.he_bundle import (
    HEBundleIntegrityError,
    manifest_path,
    verify_federation_block,
    verify_he_bundle,
)
from hesurrogate.bundle.registry import HEModelRegistry
from hesurrogate.federation import export_model_card, save_model_card

FEATURES = ["f0", "f1", "f2", "f3"]
DTYPES = ["float64"] * 4


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(mount_runtime=False))


def _frame(seed: int):
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        class_sep=2.0,
        random_state=seed,
    )
    frame = pd.DataFrame(X, columns=FEATURES)
    frame["y"] = y.astype(float)
    return frame, X, y


def _upload_card(client, task, tmp_path, party, estimator, *, preprocessor_sha256=None):
    card = export_model_card(
        estimator,
        feature_names=FEATURES,
        dtypes=DTYPES,
        party_id=party,
        preprocessor_sha256=preprocessor_sha256,
    )
    path = save_model_card(tmp_path / f"{party}-{task}.modelcard", card)
    response = client.post(
        f"/api/federation/{task}/imports",
        files={"file": ("card.modelcard", path.read_bytes(), "application/octet-stream")},
    )
    assert response.status_code == 201, response.text
    return response.json(), card


def _setup_task(client, tmp_path, *, kind: str = "linear", preprocessor=None):
    task = f"fedagg-{uuid.uuid4().hex[:8]}"
    frame, X, y = _frame(0)
    for name in ("train", "calibration"):
        response = client.post(
            f"/api/datasets/{task}/partitions",
            files={
                "file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")
            },
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201, response.text
    import_ids = []
    estimators = []
    for index, party in enumerate(("party-a", "party-b")):
        train_frame, train_X, train_y = _frame(10 + index)
        if kind == "tree":
            estimator = DecisionTreeClassifier(max_depth=2, random_state=index).fit(
                train_X, train_y
            )
        else:
            estimator = LogisticRegression(max_iter=500).fit(train_X, train_y)
        record, _ = _upload_card(
            client, task, tmp_path, party, estimator, preprocessor_sha256=preprocessor
        )
        import_ids.append(record["import_id"])
        estimators.append(estimator)
    return task, import_ids, estimators, X, y


def _wait(client, task, job_id, timeout: float = 240.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = client.get(f"/api/jobs/{job_id}").json()
        if record.get("status") not in ("queued", "running"):
            return record
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def test_aggregate_mean_creates_a_draft_and_compiles_through_bundle_route(client, tmp_path):
    task, import_ids, estimators, X, y = _setup_task(client, tmp_path)
    response = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "preprocessor": {"kind": "identity"}, "n_bits": 4},
    )
    assert response.status_code == 201, response.text
    draft = response.json()
    aggregation_id = draft["aggregation_id"]
    assert draft["strategy"] == "mean"
    assert draft["n_parties"] == 2
    assert draft["dp"] == "none"
    assert draft["preprocessor_policy"]["kind"] == "identity"
    assert [party["party_id"] for party in draft["parties"]] == ["party-a", "party-b"]
    assert [party["weight"] for party in draft["parties"]] == [0.5, 0.5]
    assert all(len(party["import_sha256"]) == 64 for party in draft["parties"])
    assert set(draft["federation"]) >= {
        "schema_version",
        "aggregation_id",
        "strategy",
        "parties",
        "schema_sha256",
        "preprocessor_sha256",
        "dp",
        "n_bits",
        "created_at",
    }

    directory = settings.task_federation_dir(task, kind="aggregations") / aggregation_id
    assert {path.name for path in directory.iterdir()} == {
        "federation.json",
        "aggregated.modelcard",
        "preprocessor.joblib",
    }
    on_disk = json.loads((directory / "federation.json").read_text(encoding="utf-8"))
    assert on_disk["aggregation_id"] == aggregation_id
    assert on_disk["parties"] == draft["parties"]

    assert client.get(f"/api/federation/{task}/aggregations/{aggregation_id}").status_code == 200
    listed = client.get(f"/api/federation/{task}/aggregations").json()
    assert listed["count"] == 1
    assert listed["aggregations"][0]["aggregation_id"] == aggregation_id

    # Re-aggregation creates a new id; the earlier draft is untouched.
    second = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "preprocessor": {"kind": "identity"}, "n_bits": 4},
    )
    assert second.status_code == 201
    assert second.json()["aggregation_id"] != aggregation_id
    assert client.get(f"/api/federation/{task}/aggregations").json()["count"] == 2

    # Compile through the existing bundle route with federation_aggregation.
    submitted = client.post(
        f"/api/bundles/{task}/v1/compile",
        json={
            "federation_aggregation": aggregation_id,
            "partition": "train",
            "calibration_partition": "calibration",
            "n_verify_samples": 3,
        },
    )
    assert submitted.status_code == 202, submitted.text
    assert submitted.json()["aggregation_id"] == aggregation_id
    record = _wait(client, task, submitted.json()["job_id"])
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert result["passed"] is True, result.get("stage")
    assert result["verified"] is True
    assert result["aggregation_id"] == aggregation_id

    registry = HEModelRegistry(settings.registry_dir)
    bundle_path = registry.bundle_path(task, "v1")
    verdict = verify_he_bundle(bundle_path)
    assert verdict["verified"] is True
    manifest = json.loads(manifest_path(bundle_path).read_text(encoding="utf-8"))
    assert manifest["configuration"]["federation"] == on_disk
    assert len(manifest["configuration"]["federation"]["parties"]) == 2
    bundle = registry.load_version(task, "v1", verify=True)
    assert bundle.federation == on_disk
    assert bundle.feature_schema["n_features_client"] == 4
    assert result["metrics"]["metrics_mode"] in ("clear", "simulate")
    run_config = client.get(f"/api/bundles/{task}/v1/run-config").json()
    assert run_config["federation"] == on_disk
    assert run_config["differential_privacy"] == "DP: none"
    report = client.get(f"/api/bundles/{task}/v1/report.md")
    assert report.status_code == 200
    assert "Differential privacy: DP: none" in report.text

    # Unknown aggregation id is a 404 before any job exists.
    missing = client.post(
        f"/api/bundles/{task}/v2/compile",
        json={"federation_aggregation": "does-not-exist"},
    )
    assert missing.status_code == 404


def test_sample_weighted_and_fit_preprocessor_policy(client, tmp_path):
    task, import_ids, estimators, X, y = _setup_task(client, tmp_path)
    response = client.post(
        f"/api/federation/{task}/aggregate",
        json={
            "strategy": "sample_weighted",
            "weights": {"party-a": 1.0, "party-b": 3.0},
            "preprocessor": {
                "kind": "fit",
                "partition": "train",
                "transformer": "StandardScaler",
            },
            "n_bits": 4,
        },
    )
    assert response.status_code == 201, response.text
    draft = response.json()
    assert draft["preprocessor_policy"]["kind"] == "fit"
    assert draft["preprocessor_policy"]["transformer"] == "StandardScaler"
    assert draft["preprocessor_policy"]["partition"] == "train"
    assert [party["weight"] for party in draft["parties"]] == [0.25, 0.75]
    merged_coef = (
        0.25 * estimators[0].coef_ + 0.75 * estimators[1].coef_
    )
    np.testing.assert_allclose(
        draft["aggregated_model"]["arrays"]["coef"]["shape"], [1, 4]
    )
    # The draft's modelcard is the weighted average card.
    from hesurrogate.federation import load_model_card

    directory = settings.task_federation_dir(task, kind="aggregations") / draft["aggregation_id"]
    card = load_model_card(directory / "aggregated.modelcard")
    np.testing.assert_allclose(card.arrays["coef"], merged_coef, atol=1e-12)


def test_aggregate_refusals_schema_weights_policy_and_counts(client, tmp_path):
    task, import_ids, estimators, X, y = _setup_task(client, tmp_path)

    # A mismatched card joins a fresh task so the default all-imports aggregation sees it.
    frame, _, _ = _frame(30)
    mismatch_task = f"fedagg-{uuid.uuid4().hex[:8]}"
    for name in ("train",):
        response = client.post(
            f"/api/datasets/{mismatch_task}/partitions",
            files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
            data={"name": name, "target": "y"},
        )
        assert response.status_code == 201
    base_card = export_model_card(
        estimators[0], feature_names=FEATURES, dtypes=DTYPES, party_id="party-a"
    )
    path_a = save_model_card(tmp_path / "base.modelcard", base_card)
    assert (
        client.post(
            f"/api/federation/{mismatch_task}/imports",
            files={"file": ("a.modelcard", path_a.read_bytes(), "application/octet-stream")},
        ).status_code
        == 201
    )
    renamed = export_model_card(
        estimators[1],
        feature_names=["f0", "renamed", "f2", "f3"],
        dtypes=DTYPES,
        party_id="party-b",
    )
    path_b = save_model_card(tmp_path / "renamed.modelcard", renamed)
    assert (
        client.post(
            f"/api/federation/{mismatch_task}/imports",
            files={"file": ("b.modelcard", path_b.read_bytes(), "application/octet-stream")},
        ).status_code
        == 201
    )
    mismatch = client.post(
        f"/api/federation/{mismatch_task}/aggregate",
        json={"strategy": "mean", "preprocessor": {"kind": "identity"}},
    )
    assert mismatch.status_code == 422, mismatch.text
    assert "feature schema mismatch" in mismatch.json()["detail"]
    assert "feature_names" in mismatch.json()["detail"]
    assert client.get(f"/api/federation/{mismatch_task}/aggregations").json()["count"] == 0

    # Preprocessor mismatch: wrong declared digest with the identity policy.
    pre_task = f"fedagg-{uuid.uuid4().hex[:8]}"
    frame_pre, _, _ = _frame(31)
    client.post(
        f"/api/datasets/{pre_task}/partitions",
        files={"file": ("train.csv", frame_pre.to_csv(index=False).encode(), "text/csv")},
        data={"name": "train", "target": "y"},
    )
    good = export_model_card(
        estimators[0], feature_names=FEATURES, dtypes=DTYPES, party_id="party-a"
    )
    wrong = export_model_card(
        estimators[1],
        feature_names=FEATURES,
        dtypes=DTYPES,
        party_id="party-b",
        preprocessor_sha256="d" * 64,
    )
    for name, card in (("good", good), ("wrong", wrong)):
        path = save_model_card(tmp_path / f"{name}-{pre_task}.modelcard", card)
        assert (
            client.post(
                f"/api/federation/{pre_task}/imports",
                files={"file": (f"{name}.modelcard", path.read_bytes(),
                                 "application/octet-stream")},
            ).status_code
            == 201
        )
    bad_pre = client.post(
        f"/api/federation/{pre_task}/aggregate",
        json={"strategy": "mean", "preprocessor": {"kind": "identity"}},
    )
    assert bad_pre.status_code == 422
    assert "preprocessor_sha256 mismatch" in bad_pre.json()["detail"]

    # Counts and request validation.
    empty_task = f"fedagg-{uuid.uuid4().hex[:8]}"
    none_selected = client.post(
        f"/api/federation/{empty_task}/aggregate",
        json={"strategy": "mean"},
    )
    assert none_selected.status_code == 409
    assert "at least two" in none_selected.json()["detail"]

    one = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "import_ids": import_ids[:1]},
    )
    assert one.status_code == 409
    unknown_import = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "import_ids": import_ids + ["missing"]},
    )
    assert unknown_import.status_code == 404
    weights_on_mean = client.post(
        f"/api/federation/{task}/aggregate",
        json={
            "strategy": "mean",
            "weights": {"party-a": 1.0, "party-b": 1.0},
        },
    )
    assert weights_on_mean.status_code == 422
    assert "only used by strategy 'sample_weighted'" in weights_on_mean.json()["detail"]
    fit_without_partition = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "preprocessor": {"kind": "fit"}},
    )
    assert fit_without_partition.status_code == 422
    assert "needs a coordinator partition" in fit_without_partition.json()["detail"]


def test_forest_union_aggregation_draft(client, tmp_path):
    task, _, _, _, _ = _setup_task(client, tmp_path, kind="tree")
    response = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "forest_union", "preprocessor": {"kind": "identity"}},
    )
    assert response.status_code == 201, response.text
    draft = response.json()
    assert draft["strategy"] == "forest_union"
    assert draft["aggregated_model"]["hyperparams"]["n_trees"] == 2
    assert draft["aggregated_model"]["hyperparams"]["n_trees_by_party"] == {
        "party-a": 1,
        "party-b": 1,
    }
    assert all("weight" not in party for party in draft["parties"])


def test_supplied_preprocessor_policy_uses_a_registered_bundles_joblib(client, tmp_path):
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from hesurrogate.federation import preprocessor_sha256

    task = f"fedagg-{uuid.uuid4().hex[:8]}"
    frame, X, _y = _frame(40)
    for name in ("train", "calibration"):
        assert (
            client.post(
                f"/api/datasets/{task}/partitions",
                files={"file": (f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv")},
                data={"name": name, "target": "y"},
            ).status_code
            == 201
        )
    pipeline = Pipeline([("standardscaler", StandardScaler().fit(X))])
    digest = preprocessor_sha256(pipeline)
    # A minimal registered-style bundle directory carrying only preprocessor.joblib.
    source_dir = HEModelRegistry(settings.registry_dir).bundle_path(task, "base")
    source_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": pipeline,
            "schema": {
                "client_feature_names": FEATURES,
                "n_features_client": 4,
                "n_features_transformed": 4,
                "task": "classifier",
                "classes": [0, 1],
            },
        },
        source_dir / "preprocessor.joblib",
    )
    for index, party in enumerate(("party-a", "party-b")):
        train_X = make_classification(
            n_samples=60,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            class_sep=2.0,
            random_state=50 + index,
        )
        estimator = LogisticRegression(max_iter=500).fit(*train_X)
        card = export_model_card(
            estimator,
            feature_names=FEATURES,
            dtypes=DTYPES,
            party_id=party,
            preprocessor_sha256=digest,
        )
        path = save_model_card(tmp_path / f"supplied-{party}.modelcard", card)
        assert (
            client.post(
                f"/api/federation/{task}/imports",
                files={"file": ("card.modelcard", path.read_bytes(), "application/octet-stream")},
            ).status_code
            == 201
        )
    response = client.post(
        f"/api/federation/{task}/aggregate",
        json={
            "strategy": "mean",
            "preprocessor": {"kind": "supplied", "source_version": "base"},
        },
    )
    assert response.status_code == 201, response.text
    draft = response.json()
    assert draft["preprocessor_policy"]["kind"] == "supplied"
    assert draft["preprocessor_policy"]["source_version"] == "base"
    assert draft["preprocessor_sha256"] == digest
    missing_version = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "preprocessor": {"kind": "supplied"}},
    )
    assert missing_version.status_code == 422
    assert "source_version" in missing_version.json()["detail"]
    absent_bundle = client.post(
        f"/api/federation/{task}/aggregate",
        json={
            "strategy": "mean",
            "preprocessor": {"kind": "supplied", "source_version": "nope"},
        },
    )
    assert absent_bundle.status_code == 422
    assert "does not exist" in absent_bundle.json()["detail"]


def test_verify_federation_block_checks_structure():
    valid = {
        "schema_version": "1",
        "aggregation_id": "abc123",
        "strategy": "mean",
        "parties": [{"party_id": "p", "import_id": "i", "import_sha256": "a" * 64}],
        "schema_sha256": "b" * 64,
        "preprocessor_sha256": "c" * 64,
        "aggregated_modelcard_sha256": "d" * 64,
        "dp": "none",
        "n_bits": 4,
        "created_at": "2026-12-23T00:00:00+00:00",
    }
    assert verify_federation_block(valid) is valid
    with pytest.raises(HEBundleIntegrityError, match="missing fields"):
        verify_federation_block({key: value for key, value in valid.items() if key != "dp"})
    with pytest.raises(HEBundleIntegrityError, match="strategy"):
        verify_federation_block({**valid, "strategy": "median"})
    with pytest.raises(HEBundleIntegrityError, match="parties"):
        verify_federation_block({**valid, "parties": []})
    with pytest.raises(HEBundleIntegrityError, match="import_sha256"):
        verify_federation_block(
            {**valid, "parties": [{"party_id": "p", "import_id": "i", "import_sha256": "x"}]}
        )
    with pytest.raises(HEBundleIntegrityError, match="n_bits"):
        verify_federation_block({**valid, "n_bits": 0})
    with pytest.raises(HEBundleIntegrityError, match="dp"):
        verify_federation_block({**valid, "dp": "maybe"})


def test_dp_aggregation_records_block_compiles_and_surfaces_label(client, tmp_path):
    task, _import_ids, _estimators, _X, _y = _setup_task(client, tmp_path)
    dp_request = {
        "enabled": True,
        "epsilon": 1.0,
        "delta": 1e-5,
        "clip_norm": 1.0,
        "seed": 7,
    }
    response = client.post(
        f"/api/federation/{task}/aggregate",
        json={
            "strategy": "mean",
            "preprocessor": {"kind": "identity"},
            "dp": dp_request,
        },
    )
    assert response.status_code == 201, response.text
    draft = response.json()
    block = draft["dp"]
    assert block["mechanism"] == "gaussian"
    assert block["accountant"] == "analytic-gaussian"
    assert block["epsilon"] == 1.0
    assert block["delta"] == 1e-5
    assert block["clip_norm"] == 1.0
    assert block["n_parties"] == 2
    assert block["sensitivity"] == pytest.approx(1.0)
    assert block["sigma"] > 0
    assert block["seed"] == 7
    assert block["check"]["delta_le_requested"] is True

    directory = (
        settings.task_federation_dir(task, kind="aggregations") / draft["aggregation_id"]
    )
    on_disk = json.loads((directory / "federation.json").read_text(encoding="utf-8"))
    assert on_disk["dp"] == block
    assert client.get(f"/api/federation/{task}/aggregations/{draft['aggregation_id']}").json()[
        "dp"
    ] == block

    submitted = client.post(
        f"/api/bundles/{task}/v1/compile",
        json={
            "federation_aggregation": draft["aggregation_id"],
            "partition": "train",
            "calibration_partition": "calibration",
            "n_verify_samples": 3,
        },
    )
    assert submitted.status_code == 202, submitted.text
    record = _wait(client, task, submitted.json()["job_id"])
    assert record["status"] == "completed", record.get("error")
    result = record["result"]
    assert result["passed"] is True, result.get("stage")
    assert result["verified"] is True

    registry = HEModelRegistry(settings.registry_dir)
    bundle_path = registry.bundle_path(task, "v1")
    verify_he_bundle(bundle_path)
    manifest = json.loads(manifest_path(bundle_path).read_text(encoding="utf-8"))
    assert manifest["configuration"]["federation"]["dp"] == block
    assert any("differential privacy" in gap.lower() for gap in manifest["known_gaps"])

    label = "DP: ε=1.0, δ=1e-05"
    run_config = client.get(f"/api/bundles/{task}/v1/run-config").json()
    assert run_config["differential_privacy"] == label
    report = client.get(f"/api/bundles/{task}/v1/report.md")
    assert report.status_code == 200
    assert f"Differential privacy: {label}" in report.text

    gates = client.post(f"/api/gates/{task}/v1/evaluate", json={"partition": "train"})
    assert gates.status_code == 200, gates.text
    assert gates.json()["differential_privacy"] == label


def test_dp_refusals_via_api(client, tmp_path):
    task, import_ids, _estimators, _X, _y = _setup_task(client, tmp_path)
    base_dp = {"enabled": True, "epsilon": 1.0, "delta": 1e-5, "clip_norm": 1.0, "seed": 0}
    cases = [
        (
            {"strategy": "mean", "dp": {**base_dp, "epsilon": None}},
            "dp.epsilon is missing",
        ),
        (
            {"strategy": "mean", "dp": {**base_dp, "epsilon": 0.0}},
            "dp.epsilon must be finite and positive",
        ),
        (
            {"strategy": "mean", "dp": {**base_dp, "delta": 0.2}},
            "must be < 0.1",
        ),
        (
            {"strategy": "mean", "dp": {**base_dp, "clip_norm": 0.0}},
            "dp.clip_norm must be finite and positive",
        ),
    ]
    for body, needle in cases:
        response = client.post(f"/api/federation/{task}/aggregate", json=body)
        assert response.status_code == 422, (body, response.text)
        assert needle in response.json()["detail"]

    single = client.post(
        f"/api/federation/{task}/aggregate",
        json={"strategy": "mean", "import_ids": import_ids[:1], "dp": base_dp},
    )
    assert single.status_code == 422
    assert single.headers.get("X-Reason") == "dp-single-party"

    tree_task, _ids, _estimators, _X, _y = _setup_task(client, tmp_path, kind="tree")
    forest = client.post(
        f"/api/federation/{tree_task}/aggregate",
        json={"strategy": "forest_union", "dp": base_dp},
    )
    assert forest.status_code == 422
    assert "forest_union" in forest.json()["detail"]
    assert client.get(f"/api/federation/{task}/aggregations").json()["count"] == 0
