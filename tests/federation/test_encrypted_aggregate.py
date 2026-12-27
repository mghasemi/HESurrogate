"""Encrypted federated aggregation over OpenFHE (plan G4.3).

Fast tier: parameter codec, contribution/aggregate envelopes, policy/weights/schema
validation and party-share files (no OpenFHE key generation).
Tier 2 (``fhe_execute``): 3-silo CKKS DKG → local HESurrogate fits → encrypted
parameter weighted average → collective decryption → global model vs plaintext
aggregation; plus encrypted out-of-fold prediction averaging for tree models.
"""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.backends import KeyMaterial, OpenFHEBackend
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.federation import (
    AGGREGATE_SCHEMA,
    CONTRIBUTION_SCHEMA,
    EncryptedAggregate,
    EncryptedAggregationError,
    EncryptedContribution,
    EncryptedFederationAggregator,
    EncryptedFederationSession,
    FederatedAggregator,
    ModelCard,
    aggregate_parameters,
    aggregate_predictions,
    combine_decryption_shares,
    decrypt_aggregated_parameters,
    decrypt_aggregated_predictions,
    decryption_share,
    export_model_card,
    flatten_model_card,
    load_party_share,
    predictions_from_flat,
    reconstruct_model_card,
    save_party_share,
)
from hesurrogate.federation.encrypted import aggregate_fingerprint
from hesurrogate.federation.model_card import validate_model_card

FEATURES = ["f0", "f1", "f2", "f3"]
DTYPES = ["float64"] * 4
requires_openfhe = pytest.mark.skipif(
    not OpenFHEBackend.is_available(), reason="optional openfhe wheel is not installed"
)


def _linear_card(party: str, index: int, *, seed: int = 0) -> ModelCard:
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        class_sep=2.0,
        random_state=seed + index,
    )
    estimator = get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=300)
    pipeline = SplitFHEPipeline([("estimator", estimator)]).fit(X, y)
    return export_model_card(
        pipeline.fhe_estimator,
        feature_names=FEATURES,
        dtypes=DTYPES,
        party_id=party,
    )


def _public_envelope(key_id: str = "key-1", scheme: str = "CKKS", batch_size: int = 8) -> bytes:
    payload = {
        "schema": "hesurrogate-openfhe-public-context/1",
        "backend": "openfhe",
        "scheme": scheme,
        "key_id": key_id,
        "config": {
            "scheme": scheme,
            "batch_size": batch_size,
            "multiplicative_depth": 1,
            "scaling_mod_size": 40,
            "first_mod_size": 50,
            "plaintext_modulus": 65537,
        },
        "crypto_context": "Y3R4",
        "public_key": "cHVi",
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parameter_metadata(**overrides) -> dict:
    metadata = {
        "family": "linear",
        "feature_names": FEATURES,
        "dtypes": DTYPES,
        "hyperparams": {"task": "classifier", "estimator": "LogisticRegression"},
        "entries": [
            {"key": "coef", "shape": [1, 4], "dtype": "float64"},
            {"key": "intercept", "shape": [1], "dtype": "float64"},
        ],
        "n_params": 5,
        "classes": [0, 1],
        "classes_dtype": "int64",
        "row_width": 8,
        "n_chunks": 1,
        "input_ndim": 2,
    }
    metadata.update(overrides)
    return metadata


def _contribution(
    party_id: str = "silo-a",
    *,
    kind: str = "parameters",
    metadata: dict | None = None,
    key_id: str = "key-1",
    scheme: str = "CKKS",
    payloads: list[bytes] | None = None,
) -> EncryptedContribution:
    if metadata is None:
        metadata = _parameter_metadata() if kind == "parameters" else {
            "shape": [3, 2],
            "n_values": 6,
            "row_width": 8,
            "n_chunks": 1,
            "input_ndim": 2,
            "model_family": "DecisionTree",
            "extra": {},
        }
    return EncryptedContribution(
        kind=kind,
        party_id=party_id,
        key_id=key_id,
        scheme=scheme,
        payloads=payloads or [b"ciphertext"],
        metadata=metadata,
    )


def test_flatten_and_reconstruct_linear_model_card_roundtrip():
    card = _linear_card("silo-a", 0)
    flat, layout = flatten_model_card(card)
    assert flat.shape == (5,)
    assert layout["family"] == "linear"
    assert layout["n_params"] == 5
    assert [entry["key"] for entry in layout["entries"]] == ["coef", "intercept"]
    np.testing.assert_allclose(flat[:4], card.arrays["coef"].ravel())
    np.testing.assert_allclose(flat[4:], card.arrays["intercept"].ravel())
    aggregate = EncryptedAggregate(
        kind="parameters",
        key_id="key-1",
        scheme="CKKS",
        payloads=[b"x"],
        metadata={
            "layout": layout,
            "party_ids": ["silo-a", "silo-b"],
            "weights": {"silo-a": 0.5, "silo-b": 0.5},
            "strategy": "mean",
            "n_values": 5,
            "row_width": 8,
            "n_chunks": 1,
            "input_ndim": 2,
        },
    )
    rebuilt = reconstruct_model_card(aggregate, flat)
    validate_model_card(rebuilt)
    assert rebuilt.party_id.startswith("encrypted-")
    assert rebuilt.hyperparams["estimator"] == "federated_encrypted_mean"
    assert rebuilt.hyperparams["encryption"]["backend"] == "openfhe"
    np.testing.assert_array_equal(rebuilt.arrays["coef"], card.arrays["coef"])
    np.testing.assert_array_equal(rebuilt.arrays["intercept"], card.arrays["intercept"])
    np.testing.assert_array_equal(rebuilt.arrays["classes"], card.arrays["classes"])
    with pytest.raises(EncryptedAggregationError, match="layout expects 5"):
        reconstruct_model_card(aggregate, np.zeros(4))


def test_flatten_torch_state_and_refuse_tree_models():
    torch_card = ModelCard(
        family="torch_state",
        feature_names=["x0", "x1"],
        dtypes=["float64", "float64"],
        hyperparams={
            "estimator": "Sequential",
            "architecture": [{"type": "Linear", "in_features": 2, "out_features": 1, "bias": True}],
        },
        arrays={
            "0.weight": np.array([[0.2, -0.4]], dtype=np.float32),
            "0.bias": np.array([0.1], dtype=np.float32),
        },
        party_id="neural-a",
    )
    flat, layout = flatten_model_card(torch_card)
    assert flat.shape == (3,)
    assert [entry["key"] for entry in layout["entries"]] == ["0.bias", "0.weight"]
    assert layout["entries"][0]["dtype"] == "float32"
    aggregate = EncryptedAggregate(
        kind="parameters",
        key_id="k",
        scheme="CKKS",
        payloads=[b"x"],
        metadata={
            "layout": layout,
            "party_ids": ["neural-a"],
            "weights": {"neural-a": 1.0},
            "strategy": "mean",
            "n_values": 3,
            "row_width": 8,
            "n_chunks": 1,
            "input_ndim": 2,
        },
    )
    rebuilt = reconstruct_model_card(aggregate, flat)
    np.testing.assert_array_equal(rebuilt.arrays["0.bias"], torch_card.arrays["0.bias"])
    np.testing.assert_array_equal(rebuilt.arrays["0.weight"], torch_card.arrays["0.weight"])

    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(
        np.zeros((6, 2)), np.array([0, 1, 0, 1, 0, 1])
    )
    tree_card = export_model_card(
        tree, feature_names=["x0", "x1"], dtypes=["float64", "float64"], party_id="tree-a"
    )
    with pytest.raises(EncryptedAggregationError, match="out-of-fold predictions"):
        flatten_model_card(tree_card)


def test_predictions_from_flat_checks_kind_and_shape():
    aggregate = EncryptedAggregate(
        kind="predictions",
        key_id="k",
        scheme="CKKS",
        payloads=[b"x"],
        metadata={"shape": [2, 3], "n_values": 6},
    )
    values = predictions_from_flat(aggregate, np.arange(6, dtype=float))
    assert values.shape == (2, 3)
    np.testing.assert_array_equal(values, np.arange(6).reshape(2, 3))
    with pytest.raises(EncryptedAggregationError, match="expected 6"):
        predictions_from_flat(aggregate, np.arange(5, dtype=float))
    wrong_kind = EncryptedAggregate(
        kind="parameters", key_id="k", scheme="CKKS", payloads=[b"x"], metadata={}
    )
    with pytest.raises(EncryptedAggregationError, match="not predictions"):
        predictions_from_flat(wrong_kind, np.arange(6, dtype=float))
    with pytest.raises(EncryptedAggregationError, match="no prediction shape"):
        predictions_from_flat(
            EncryptedAggregate(kind="predictions", key_id="k", scheme="CKKS", payloads=[b"x"]),
            np.arange(1, dtype=float),
        )


def test_contribution_and_aggregate_envelopes_roundtrip_and_refuse_malformed():
    contribution = _contribution()
    payload = json.loads(contribution.to_bytes())
    assert payload["schema"] == CONTRIBUTION_SCHEMA
    assert payload["payloads"] == ["Y2lwaGVydGV4dA=="]
    loaded = EncryptedContribution.from_bytes(contribution.to_bytes())
    assert loaded.kind == contribution.kind and loaded.party_id == contribution.party_id
    assert loaded.payloads == contribution.payloads and loaded.metadata == contribution.metadata
    aggregate = EncryptedAggregate(
        kind="parameters",
        key_id="key-1",
        scheme="CKKS",
        payloads=[b"ciphertext"],
        metadata={"party_ids": ["a", "b"], "weights": {"a": 0.5, "b": 0.5}},
    )
    parsed = EncryptedAggregate.from_bytes(aggregate.to_bytes())
    assert parsed.kind == aggregate.kind and parsed.payloads == aggregate.payloads
    assert json.loads(aggregate.to_bytes())["schema"] == AGGREGATE_SCHEMA
    assert len(aggregate_fingerprint(aggregate)) == 64

    cases = [
        (b"not-json", "valid JSON"),
        (b"{}", "exactly keys"),
    ]
    for blob, message in cases:
        with pytest.raises(EncryptedAggregationError, match=message):
            EncryptedContribution.from_bytes(blob)
        with pytest.raises(EncryptedAggregationError, match=message):
            EncryptedAggregate.from_bytes(blob)
    base = json.loads(contribution.to_bytes())
    variants = [
        ({**base, "schema": "bad"}, "schema"),
        ({**base, "kind": "weights"}, "kind"),
        ({**base, "party_id": ""}, "party_id"),
        ({**base, "key_id": ""}, "key_id"),
        ({**base, "scheme": "RSA"}, "scheme"),
        ({**base, "metadata": []}, "metadata"),
        ({**base, "payloads": []}, "no encrypted payloads"),
        ({**base, "payloads": ["!!!"]}, "base64"),
    ]
    for payload_dict, message in variants:
        with pytest.raises(EncryptedAggregationError, match=message):
            EncryptedContribution.from_bytes(json.dumps(payload_dict).encode())
    agg_base = json.loads(aggregate.to_bytes())
    for payload_dict, message in [
        ({**agg_base, "schema": "bad"}, "schema"),
        ({**agg_base, "kind": "bad"}, "kind"),
        ({**agg_base, "scheme": "bad"}, "scheme"),
        ({**agg_base, "metadata": []}, "metadata"),
        ({**agg_base, "payloads": []}, "no encrypted payloads"),
        ({**agg_base, "payloads": ["!!!"]}, "base64"),
    ]:
        with pytest.raises(EncryptedAggregationError, match=message):
            EncryptedAggregate.from_bytes(json.dumps(payload_dict).encode())


def test_session_setup_validates_party_ids_before_keygen():
    for party_ids, message in [
        (["only-one"], "at least two"),
        (["a", "a"], "unique"),
        (["a", ""], "non-empty"),
        ([], "at least two"),
    ]:
        with pytest.raises(EncryptedAggregationError, match=message):
            EncryptedFederationSession.create(party_ids)


def test_party_share_file_roundtrip_and_mode(tmp_path):
    material = KeyMaterial(
        backend="openfhe",
        key_id="key-1",
        public_key=_public_envelope(key_id="key-1"),
        metadata={
            "scheme": "CKKS",
            "participants": 2,
            "threshold": 2,
            "party_id": 0,
            "config": {"batch_size": 8, "multiplicative_depth": 1},
        },
        secret_key=b"secret-share-bytes",
    )
    path = save_party_share(tmp_path / "share.json", material)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = load_party_share(path)
    assert loaded.secret_key == material.secret_key
    assert loaded.key_id == material.key_id
    assert loaded.metadata["party_id"] == 0
    path.unlink()
    with pytest.raises(EncryptedAggregationError, match="does not exist"):
        load_party_share(path)


def test_aggregator_validates_public_context():
    backend = OpenFHEBackend()
    aggregator = EncryptedFederationAggregator(
        backend, _public_envelope(), key_id="key-1", scheme="CKKS"
    )
    assert aggregator.key_id == "key-1" and aggregator.scheme == "CKKS"
    with pytest.raises(EncryptedAggregationError, match="does not match public context"):
        EncryptedFederationAggregator(backend, _public_envelope(), scheme="BFV")
    with pytest.raises(EncryptedAggregationError, match="does not match public context"):
        EncryptedFederationAggregator(backend, _public_envelope(), key_id="other")
    with pytest.raises(EncryptedAggregationError, match="invalid public context"):
        EncryptedFederationAggregator(backend, b"{}")


def test_aggregation_validation_rejects_bad_contributions_and_weights():
    backend = OpenFHEBackend(batch_size=8)
    public = _public_envelope()
    good = _contribution("a")
    with pytest.raises(EncryptedAggregationError, match="at least two"):
        aggregate_parameters(backend, public, [good])
    with pytest.raises(EncryptedAggregationError, match="duplicate party_id"):
        aggregate_parameters(backend, public, [good, _contribution("a")])
    with pytest.raises(EncryptedAggregationError, match="expected 'parameters'"):
        aggregate_parameters(backend, public, [good, _contribution("b", kind="predictions")])
    with pytest.raises(EncryptedAggregationError, match="key_id"):
        aggregate_parameters(backend, public, [good, _contribution("b", key_id="other")])
    with pytest.raises(EncryptedAggregationError, match="scheme"):
        aggregate_parameters(
            backend, public, [good, _contribution("b", scheme="BFV")]
        )
    bad_width = _contribution("b", metadata=_parameter_metadata(row_width=16))
    with pytest.raises(EncryptedAggregationError, match="row_width"):
        aggregate_parameters(backend, public, [good, bad_width])
    bad_chunks = _contribution("b", metadata=_parameter_metadata(n_chunks=2))
    with pytest.raises(EncryptedAggregationError, match="payload count"):
        aggregate_parameters(backend, public, [good, bad_chunks])
    layout_mismatch = [
        ({"family": "torch_state"}, "layout field 'family'"),
        ({"n_params": 9}, "layout field 'n_params'"),
        ({"entries": []}, "layout field 'entries'"),
        ({"classes": [0, 1, 2]}, "layout field 'classes'"),
        ({"feature_names": ["x"]}, "feature schema"),
        ({"dtypes": ["float32"]}, "feature schema"),
        ({"hyperparams": {"task": "regressor", "estimator": "LogisticRegression"}}, "task"),
        ({"hyperparams": {"task": "classifier", "architecture": []}}, "architecture"),
        ({"n_chunks": 2}, "chunk counts"),
    ]
    for override, message in layout_mismatch:
        payloads = [b"ciphertext", b"ciphertext-2"] if override.get("n_chunks") == 2 else None
        other = _contribution(
            "b", metadata=_parameter_metadata(**override), payloads=payloads
        )
        with pytest.raises(EncryptedAggregationError, match=message):
            aggregate_parameters(backend, public, [good, other])
    prediction = _contribution("a", kind="predictions")
    for override, message in [
        ({"shape": [2, 3]}, "prediction field 'shape'"),
        ({"n_values": 5}, "prediction field 'n_values'"),
        ({"n_chunks": 2}, "prediction field 'n_chunks'"),
        ({"row_width": 16}, "row_width"),
    ]:
        payloads = [b"ciphertext", b"ciphertext-2"] if override.get("n_chunks") == 2 else None
        other = _contribution("b", kind="predictions", metadata={
            **prediction.metadata,
            **override,
        }, payloads=payloads)
        with pytest.raises(EncryptedAggregationError, match=message):
            aggregate_predictions(backend, public, [prediction, other])
    b = _contribution("b")
    weight_cases = [
        ({"a": 1.0}, "missing"),
        ({"a": 1.0, "b": 1.0, "c": 1.0}, "unknown"),
        ({"a": 0.0, "b": 1.0}, "finite and positive"),
        ({"a": -1.0, "b": 1.0}, "finite and positive"),
        ({"a": float("nan"), "b": 1.0}, "finite and positive"),
        ({"a": True, "b": 1.0}, "must be numeric"),
        ({"a": "1", "b": 1.0}, "must be numeric"),
        ([1.0, 2.0], "2 entries for 3 parties"),
    ]
    for weights, message in weight_cases:
        items = [good, b]
        if isinstance(weights, list):
            items = [good, b, _contribution("c")]
        with pytest.raises(EncryptedAggregationError, match=message):
            aggregate_parameters(backend, public, items, weights=weights)


def test_decryption_share_and_combine_validation_short_circuits():
    backend = OpenFHEBackend(batch_size=8)
    aggregate = EncryptedAggregate(
        kind="parameters",
        key_id="key-1",
        scheme="CKKS",
        payloads=[b"ciphertext"],
        metadata={
            "party_ids": ["a", "b", "c"],
            "weights": {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3},
            "n_values": 5,
            "row_width": 8,
            "n_chunks": 1,
            "input_ndim": 2,
            "layout": _parameter_metadata(),
        },
    )
    with pytest.raises(EncryptedAggregationError, match="no decryption shares"):
        combine_decryption_shares(backend, aggregate, [])
    with pytest.raises(EncryptedAggregationError, match="all 3 party shares"):
        combine_decryption_shares(backend, aggregate, [b"s1", b"s2"])
    wrong_key = KeyMaterial(
        backend="openfhe",
        key_id="wrong",
        public_key=_public_envelope(),
        metadata={"scheme": "CKKS", "participants": 3, "party_id": 0},
        secret_key=b"s",
    )
    with pytest.raises(EncryptedAggregationError, match="does not match aggregate"):
        decryption_share(backend, aggregate, wrong_key)


def test_importing_encrypted_federation_does_not_import_optional_backends():
    code = (
        "import sys\n"
        "import hesurrogate.federation\n"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('concrete','torch','openfhe')]\n"
        "assert not bad, bad\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@requires_openfhe
@pytest.mark.fhe_execute
def test_three_silo_encrypted_linear_aggregation_matches_plaintext(tmp_path):
    party_ids = ["silo-a", "silo-b", "silo-c"]
    cards = [_linear_card(party, index) for index, party in enumerate(party_ids)]
    session = EncryptedFederationSession.create(
        party_ids, scheme="CKKS", batch_size=4, multiplicative_depth=1
    )
    assert session.participants == 3
    assert session.party_ids == party_ids
    assert len({session.party_material(party).secret_key for party in party_ids}) == 3
    assert len({session.party_material(party).public_key for party in party_ids}) == 1
    # Each silo keeps its own 0600 share; the aggregator gets only the public context.
    loaded: dict[str, KeyMaterial] = {}
    for party in party_ids:
        share_path = session.save_party_share(party, tmp_path / f"{party}-share.json")
        assert stat.S_IMODE(share_path.stat().st_mode) == 0o600
        loaded[party] = load_party_share(share_path)
        assert loaded[party].secret_key == session.party_material(party).secret_key
    public_path = session.save_public_context(tmp_path / "public-context.json")
    public_bytes = public_path.read_bytes()
    assert b"secret" not in public_bytes
    aggregator = EncryptedFederationAggregator(session.backend, public_bytes)
    assert not hasattr(aggregator, "_parties")

    contributions = []
    for party, card in zip(party_ids, cards, strict=True):
        encrypted = session.encrypt_parameters(party, card)
        assert encrypted.kind == "parameters"
        assert encrypted.key_id == session.key_id
        assert encrypted.scheme == "CKKS"
        # 5 parameters (4 coef + intercept) with batch_size=4 -> two ciphertext chunks.
        assert len(encrypted.payloads) == 2
        assert encrypted.metadata["n_params"] == 5
        assert encrypted.metadata["n_chunks"] == 2
        contributions.append(EncryptedContribution.from_bytes(encrypted.to_bytes()))
    weights = {"silo-a": 1.0, "silo-b": 2.0, "silo-c": 3.0}
    aggregate = aggregator.aggregate_parameters(contributions, weights=weights)
    assert aggregate.metadata["party_ids"] == party_ids
    assert aggregate.metadata["strategy"] == "sample_weighted"
    assert aggregate.metadata["weights"] == {
        "silo-a": 1 / 6,
        "silo-b": 2 / 6,
        "silo-c": 3 / 6,
    }
    assert len(aggregate.payloads) == 2
    aggregate = EncryptedAggregate.from_bytes(aggregate.to_bytes())

    shares = {
        party: decryption_share(session.backend, aggregate, loaded[party])
        for party in party_ids
    }
    with pytest.raises(EncryptedAggregationError, match="all 3 party shares"):
        combine_decryption_shares(
            session.backend, aggregate, [shares[party] for party in party_ids[:2]]
        )
    result = decrypt_aggregated_parameters(session.backend, aggregate, loaded)
    result_from_shares = session.decrypt_parameters(
        aggregate, decryption_shares=[shares[party] for party in party_ids]
    )
    np.testing.assert_allclose(
        result_from_shares.card.arrays["coef"],
        result.card.arrays["coef"],
        atol=1e-3,
    )

    plain = FederatedAggregator(
        cards, strategy="sample_weighted", weights=weights
    ).aggregate()
    plain_flat, _layout = flatten_model_card(plain.card)
    np.testing.assert_allclose(result.plaintext_vector, plain_flat, atol=1e-3)
    np.testing.assert_allclose(
        result.card.arrays["coef"], plain.card.arrays["coef"], atol=1e-3
    )
    np.testing.assert_allclose(
        result.card.arrays["intercept"], plain.card.arrays["intercept"], atol=1e-3
    )
    np.testing.assert_array_equal(result.card.arrays["classes"], plain.card.arrays["classes"])
    assert result.card.hyperparams["encryption"]["backend"] == "openfhe"
    assert result.card.hyperparams["encryption"]["scheme"] == "CKKS"
    assert result.party_ids == party_ids
    np.testing.assert_allclose(result.weights, [1 / 6, 2 / 6, 3 / 6])
    X_test, y_test = make_classification(
        n_samples=40,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        class_sep=2.5,
        random_state=404,
    )
    encrypted_predictions = result.estimator.predict(X_test)
    plain_predictions = plain.estimator.predict(X_test)
    np.testing.assert_array_equal(encrypted_predictions, plain_predictions)
    assert float(np.mean(encrypted_predictions == y_test)) == float(
        np.mean(plain_predictions == y_test)
    )
    # No differential privacy is applied on the encrypted path.
    assert "dp" not in result.card.hyperparams


@requires_openfhe
@pytest.mark.fhe_execute
def test_three_silo_encrypted_tree_prediction_averaging():
    party_ids = ["tree-a", "tree-b", "tree-c"]
    X_eval, y_eval = make_classification(
        n_samples=24,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        class_sep=2.0,
        random_state=77,
    )
    local_probabilities = []
    for index in range(len(party_ids)):
        X_train, y_train = make_classification(
            n_samples=60,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            class_sep=2.0,
            random_state=100 + index,
        )
        tree = DecisionTreeClassifier(max_depth=2, random_state=index).fit(X_train, y_train)
        local_probabilities.append(tree.predict_proba(X_eval))
    session = EncryptedFederationSession.create(
        party_ids, scheme="CKKS", batch_size=8, multiplicative_depth=1
    )
    contributions = []
    for party, probabilities in zip(party_ids, local_probabilities, strict=True):
        encrypted = session.encrypt_predictions(
            party, probabilities, model_family="DecisionTreeClassifier"
        )
        assert encrypted.kind == "predictions"
        assert encrypted.metadata["shape"] == [24, 2]
        assert encrypted.metadata["n_values"] == 48
        contributions.append(EncryptedContribution.from_bytes(encrypted.to_bytes()))
    weights = {"tree-a": 2.0, "tree-b": 1.0, "tree-c": 1.0}
    aggregate = session.make_aggregator().aggregate_predictions(
        contributions, weights=weights
    )
    assert aggregate.kind == "predictions"
    assert aggregate.metadata["model_family"] == "DecisionTreeClassifier"
    aggregate = EncryptedAggregate.from_bytes(aggregate.to_bytes())
    decrypted = decrypt_aggregated_predictions(
        session.backend,
        aggregate,
        {party: session.party_material(party) for party in party_ids},
    )
    normalized = np.array([2.0, 1.0, 1.0]) / 4.0
    expected = sum(
        weight * probabilities
        for weight, probabilities in zip(normalized, local_probabilities, strict=True)
    )
    assert decrypted.shape == (24, 2)
    np.testing.assert_allclose(decrypted, expected, atol=1e-2)
    np.testing.assert_array_equal(
        np.argmax(decrypted, axis=1), np.argmax(expected, axis=1)
    )
    plain_accuracy = float(np.mean(np.argmax(expected, axis=1) == y_eval))
    encrypted_accuracy = float(np.mean(np.argmax(decrypted, axis=1) == y_eval))
    assert encrypted_accuracy == plain_accuracy


@requires_openfhe
@pytest.mark.fhe_execute
def test_encrypted_torch_state_parameter_aggregation():
    import torch
    import torch.nn as nn

    party_ids = ["neural-a", "neural-b"]
    cards = []
    for index, party in enumerate(party_ids):
        torch.manual_seed(10 + index)
        module = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
        cards.append(
            export_model_card(
                module,
                feature_names=["x0", "x1", "x2"],
                dtypes=["float64"] * 3,
                party_id=party,
            )
        )
    assert all(card.family == "torch_state" for card in cards)
    session = EncryptedFederationSession.create(
        party_ids, scheme="CKKS", batch_size=4, multiplicative_depth=1
    )
    contributions = [
        session.encrypt_parameters(party, card)
        for party, card in zip(party_ids, cards, strict=True)
    ]
    # One chunk per 4 flattened floats; 21 parameters -> 6 ciphertexts.
    assert all(len(item.payloads) == 6 for item in contributions)
    aggregate = EncryptedFederationAggregator(
        session.backend, session.export_public_context()
    ).aggregate_parameters(contributions)
    result = decrypt_aggregated_parameters(
        session.backend,
        aggregate,
        {party: session.party_material(party) for party in party_ids},
    )
    assert result.card.family == "torch_state"
    plain = FederatedAggregator(cards, strategy="mean").aggregate()
    for key in sorted(plain.card.arrays):
        if key == "classes":
            continue
        np.testing.assert_allclose(
            result.card.arrays[key], plain.card.arrays[key], atol=1e-2
        )
    probe = torch.tensor([[0.5, -1.0, 2.0], [-0.2, 0.4, 0.1]], dtype=torch.float32)
    with torch.no_grad():
        encrypted_out = result.estimator(probe).numpy()
        plain_out = plain.estimator(probe).numpy()
    np.testing.assert_allclose(encrypted_out, plain_out, atol=2e-2)
