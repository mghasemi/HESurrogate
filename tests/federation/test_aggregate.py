"""F2.1/F2.2: federated aggregation semantics, schema gate and preprocessor digests."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from hesurrogate.federation import (
    AggregationError,
    FederatedAggregator,
    ModelCard,
    card_to_estimator,
    card_to_fhe_estimator,
    check_preprocessor_match,
    export_model_card,
    identity_preprocessor_sha256,
    preprocessor_sha256,
    schema_sha256,
)

FEATURES = ["f0", "f1", "f2", "f3"]
DTYPES = ["float64"] * 4


def _data(seed: int = 0):
    return make_classification(
        n_samples=80,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=2.0,
        random_state=seed,
    )


def _linear_cards(parties=("party-a", "party-b"), preprocessor=None):
    cards = []
    for index, party in enumerate(parties):
        X, y = _data(seed=10 + index)
        estimator = LogisticRegression(max_iter=500).fit(X, y)
        cards.append(
            export_model_card(
                estimator,
                feature_names=FEATURES,
                dtypes=DTYPES,
                party_id=party,
                preprocessor_sha256=preprocessor,
            )
        )
    return cards


def test_mean_equals_manual_average_and_is_deterministic():
    cards = _linear_cards()
    result = FederatedAggregator(cards, strategy="mean").aggregate()

    expected_coef = (cards[0].arrays["coef"] + cards[1].arrays["coef"]) / 2.0
    expected_intercept = (cards[0].arrays["intercept"] + cards[1].arrays["intercept"]) / 2.0
    np.testing.assert_allclose(result.card.arrays["coef"], expected_coef, atol=1e-12)
    np.testing.assert_allclose(result.card.arrays["intercept"], expected_intercept, atol=1e-12)
    np.testing.assert_array_equal(result.card.arrays["classes"], cards[0].arrays["classes"])
    assert result.party_ids == ["party-a", "party-b"]
    assert result.weights == [0.5, 0.5]
    assert result.schema_sha256 == schema_sha256(FEATURES, DTYPES)
    assert result.card.hyperparams["n_parties"] == 2
    assert result.card.hyperparams["task"] == "classifier"

    X, _ = _data(seed=10)
    manual = LogisticRegression()
    manual.coef_ = expected_coef.copy()
    manual.intercept_ = expected_intercept.copy()
    manual.classes_ = cards[0].arrays["classes"].copy()
    manual.n_features_in_ = 4
    np.testing.assert_array_equal(result.estimator.predict(X), manual.predict(X))
    np.testing.assert_allclose(
        result.estimator.predict_proba(X), manual.predict_proba(X), atol=1e-12
    )

    reversed_result = FederatedAggregator(list(reversed(cards)), strategy="mean").aggregate()
    np.testing.assert_array_equal(
        reversed_result.card.arrays["coef"], result.card.arrays["coef"]
    )
    assert reversed_result.party_ids == result.party_ids
    assert reversed_result.card.created_at == result.card.created_at


def test_sample_weighted_uses_normalized_declared_weights_and_validates_them():
    cards = _linear_cards()
    result = FederatedAggregator(
        cards,
        strategy="sample_weighted",
        weights={"party-a": 1.0, "party-b": 3.0},
    ).aggregate()
    assert result.weights == [0.25, 0.75]
    expected = 0.25 * cards[0].arrays["coef"] + 0.75 * cards[1].arrays["coef"]
    np.testing.assert_allclose(result.card.arrays["coef"], expected, atol=1e-12)

    with pytest.raises(AggregationError, match="needs weights"):
        FederatedAggregator(cards, strategy="sample_weighted").aggregate()
    with pytest.raises(AggregationError, match="missing=\\['party-b'\\]"):
        FederatedAggregator(
            cards, strategy="sample_weighted", weights={"party-a": 1.0}
        ).aggregate()
    with pytest.raises(AggregationError, match="unknown=\\['party-z'\\]"):
        FederatedAggregator(
            cards,
            strategy="sample_weighted",
            weights={"party-a": 1.0, "party-b": 1.0, "party-z": 1.0},
        ).aggregate()
    with pytest.raises(AggregationError, match="finite and positive"):
        FederatedAggregator(
            cards, strategy="sample_weighted", weights={"party-a": 1.0, "party-b": 0.0}
        ).aggregate()
    with pytest.raises(AggregationError, match="only used by strategy 'sample_weighted'"):
        FederatedAggregator(cards, strategy="mean", weights={"party-a": 1.0, "party-b": 1.0})


def test_schema_mismatch_names_the_differing_field():
    cards = _linear_cards()
    broken = cards[1]
    cards[1] = ModelCard(
        family=broken.family,
        feature_names=["f0", "renamed", "f2", "f3"],
        dtypes=broken.dtypes,
        hyperparams=broken.hyperparams,
        arrays=broken.arrays,
        party_id=broken.party_id,
    )
    with pytest.raises(AggregationError, match="feature schema mismatch.*feature_names"):
        FederatedAggregator(cards, strategy="mean")

    dtype_broken = ModelCard(
        family=broken.family,
        feature_names=broken.feature_names,
        dtypes=["float32", "float64", "float64", "float64"],
        hyperparams=broken.hyperparams,
        arrays=broken.arrays,
        party_id=broken.party_id,
    )
    with pytest.raises(AggregationError, match="dtypes"):
        FederatedAggregator([cards[0], dtype_broken], strategy="mean")


def test_single_card_duplicate_party_and_family_refusals():
    cards = _linear_cards()
    with pytest.raises(AggregationError, match="at least two model cards"):
        FederatedAggregator(cards[:1], strategy="mean")
    duplicate = ModelCard(
        family=cards[1].family,
        feature_names=cards[1].feature_names,
        dtypes=cards[1].dtypes,
        hyperparams=cards[1].hyperparams,
        arrays=cards[1].arrays,
        party_id="party-a",
    )
    with pytest.raises(AggregationError, match="duplicate party_id"):
        FederatedAggregator([cards[0], duplicate], strategy="mean")
    with pytest.raises(AggregationError, match="unknown strategy"):
        FederatedAggregator(cards, strategy="median")

    X, y = _data(seed=3)
    trees = []
    for party, seed in (("party-a", 1), ("party-b", 2)):
        tree = DecisionTreeClassifier(max_depth=2, random_state=seed).fit(X, y)
        trees.append(
            export_model_card(tree, feature_names=FEATURES, dtypes=DTYPES, party_id=party)
        )
    with pytest.raises(AggregationError, match="forest_union"):
        FederatedAggregator(trees, strategy="mean")
    with pytest.raises(AggregationError, match="requires tree cards"):
        FederatedAggregator(cards, strategy="forest_union")
    with pytest.raises(AggregationError, match="one family"):
        FederatedAggregator([cards[0], trees[1]], strategy="mean")

    mismatched_classes = ModelCard(
        family=cards[1].family,
        feature_names=cards[1].feature_names,
        dtypes=cards[1].dtypes,
        hyperparams=cards[1].hyperparams,
        arrays={**cards[1].arrays, "classes": np.array([10, 20])},
        party_id=cards[1].party_id,
    )
    with pytest.raises(AggregationError, match="classes"):
        FederatedAggregator([cards[0], mismatched_classes], strategy="mean").aggregate()
    with pytest.raises(AggregationError, match="coef shape"):
        wider = ModelCard(
            family=cards[1].family,
            feature_names=cards[1].feature_names,
            dtypes=cards[1].dtypes,
            hyperparams=cards[1].hyperparams,
            arrays={
                **cards[1].arrays,
                "coef": np.vstack([cards[1].arrays["coef"], cards[1].arrays["coef"]]),
                "intercept": np.concatenate(
                    [cards[1].arrays["intercept"], cards[1].arrays["intercept"]]
                ),
            },
            party_id=cards[1].party_id,
        )
        FederatedAggregator([cards[0], wider], strategy="mean").aggregate()


def test_forest_union_concatenates_trees_and_averages_probabilities():
    X, y = _data(seed=5)
    cards = []
    original = []
    for party, seed in (("party-a", 1), ("party-b", 2)):
        tree = DecisionTreeClassifier(max_depth=2, random_state=seed).fit(X, y)
        original.append(tree)
        cards.append(export_model_card(tree, feature_names=FEATURES, dtypes=DTYPES, party_id=party))
    result = FederatedAggregator(cards, strategy="forest_union").aggregate()
    assert result.card.hyperparams["n_trees"] == 2
    assert result.card.hyperparams["n_trees_by_party"] == {"party-a": 1, "party-b": 1}
    assert result.weights is None
    assert type(result.estimator).__name__ == "RandomForestClassifier"
    assert len(result.estimator.estimators_) == 2
    expected = (original[0].predict_proba(X) + original[1].predict_proba(X)) / 2.0
    np.testing.assert_allclose(result.estimator.predict_proba(X), expected, atol=1e-12)
    assert np.array_equal(result.estimator.classes_, original[0].classes_)


@pytest.mark.fhe_compile
def test_forest_union_compiles_and_predicts_as_the_union():
    rng = np.random.default_rng(0)
    negatives = np.column_stack([rng.uniform(-10, -9, 20), rng.normal(0, 0.1, 20)])
    positives = np.column_stack([rng.uniform(9, 10, 20), rng.normal(0, 0.1, 20)])
    X = np.vstack([negatives, positives])
    y = np.array([0] * 20 + [1] * 20)
    cards = []
    for party, selection, seed in (
        ("party-a", slice(0, 40, 2), 0),
        ("party-b", slice(1, 40, 2), 1),
    ):
        tree = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(
            X[selection], y[selection]
        )
        cards.append(
            export_model_card(
                tree, feature_names=["x0", "x1"], dtypes=["float64", "float64"], party_id=party
            )
        )
    result = FederatedAggregator(cards, strategy="forest_union").aggregate()
    wrapper = card_to_fhe_estimator(result.card, X, n_bits=4)
    circuit = wrapper.compile(X)
    assert circuit.programmable_bootstrap_count >= 0
    simulated = np.asarray(wrapper.predict(X, fhe="simulate")).ravel()
    assert np.array_equal(simulated, result.estimator.predict(X))


def test_torch_state_mean_averages_parameters_and_refuses_architecture_mismatch():
    import torch
    import torch.nn as nn

    X = torch.randn(5, 4)

    def make(seed: int) -> nn.Sequential:
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)).eval()

    first, second = make(1), make(2)
    cards = [
        export_model_card(
            module, feature_names=FEATURES, dtypes=["float32"] * 4, party_id=party
        )
        for party, module in (("party-a", first), ("party-b", second))
    ]
    result = FederatedAggregator(cards, strategy="mean").aggregate()
    assert type(result.estimator).__name__ == "Sequential"
    manual = make(99)
    state = {
        key: 0.5 * (first.state_dict()[key] + second.state_dict()[key])
        for key in first.state_dict()
    }
    manual.load_state_dict(state)
    with torch.no_grad():
        np.testing.assert_allclose(
            result.estimator(X).detach().numpy(), manual(X).detach().numpy(), atol=1e-6
        )

    torch.manual_seed(3)
    other = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
    other_card = export_model_card(
        other, feature_names=FEATURES, dtypes=["float32"] * 4, party_id="party-c"
    )
    with pytest.raises(AggregationError, match="architecture differs"):
        FederatedAggregator([cards[0], other_card], strategy="mean").aggregate()


def test_preprocessor_digests_and_card_match_gate():
    digest = identity_preprocessor_sha256(FEATURES, DTYPES)
    assert len(digest) == 64
    assert digest == identity_preprocessor_sha256(FEATURES, DTYPES)
    assert digest != identity_preprocessor_sha256(["f0", "f1"], ["float64", "float64"])

    X, _ = _data(seed=7)
    scaler_a = StandardScaler().fit(X)
    scaler_b = StandardScaler().fit(X)
    scaler_c = MinMaxScaler().fit(X)
    assert preprocessor_sha256(scaler_a) == preprocessor_sha256(scaler_b)
    assert preprocessor_sha256(scaler_a) != preprocessor_sha256(scaler_c)

    cards = _linear_cards(preprocessor=preprocessor_sha256(scaler_a))
    report = check_preprocessor_match(cards, preprocessor_sha256=preprocessor_sha256(scaler_a))
    assert report["declared_by"] == ["party-a", "party-b"]
    assert report["undeclared"] == []

    with pytest.raises(AggregationError, match="preprocessor_sha256 mismatch.*party-a"):
        check_preprocessor_match(cards, preprocessor_sha256=preprocessor_sha256(scaler_c))

    undeclared_cards = _linear_cards(preprocessor=None)
    report = check_preprocessor_match(
        undeclared_cards, preprocessor_sha256=preprocessor_sha256(scaler_c)
    )
    assert report["undeclared"] == ["party-a", "party-b"]
    with pytest.raises(AggregationError, match="64-character hex"):
        check_preprocessor_match(cards, preprocessor_sha256="short")


def test_aggregate_module_import_does_not_pull_the_fhe_backend():
    code = (
        "import sys, hesurrogate.federation.aggregate; "
        "assert 'concrete' not in sys.modules, 'concrete imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'; print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_rebuilt_aggregated_card_compiles_to_the_same_average_estimator():
    cards = _linear_cards()
    result = FederatedAggregator(cards, strategy="mean").aggregate()
    rebuilt = card_to_estimator(result.card)
    X, _ = _data(seed=10)
    assert np.array_equal(rebuilt.predict(X), result.estimator.predict(X))


def _manual_linear_card(party: str, coef, intercept) -> ModelCard:
    return ModelCard(
        family="linear",
        feature_names=FEATURES,
        dtypes=DTYPES,
        hyperparams={"task": "classifier", "estimator": "LogisticRegression"},
        arrays={
            "coef": np.asarray(coef, dtype=float).reshape(1, -1),
            "intercept": np.asarray(intercept, dtype=float).reshape(1),
            "classes": np.array([0, 1]),
        },
        party_id=party,
    )


def test_dp_mean_is_seedable_and_records_the_full_block():
    cards = _linear_cards()
    dp = {"enabled": True, "epsilon": 1.0, "delta": 1e-5, "clip_norm": 1.0, "seed": 13}
    result = FederatedAggregator(cards, strategy="mean", dp=dp).aggregate()
    block = result.dp
    assert block is not None
    assert block["mechanism"] == "gaussian"
    assert block["accountant"] == "analytic-gaussian"
    assert block["epsilon"] == 1.0 and block["delta"] == 1e-5
    assert block["clip_norm"] == 1.0
    assert block["n_parties"] == 2
    assert block["sensitivity"] == pytest.approx(1.0)  # 2 * C * max_weight = 2*1*0.5
    assert block["sigma"] > 0
    assert block["seed"] == 13
    assert block["check"]["delta_le_requested"] is True
    assert block["check"]["delta"] <= 1e-5 * (1 + 1e-9)
    assert result.details["dp"] == block
    np.testing.assert_array_equal(
        result.card.arrays["classes"], cards[0].arrays["classes"]
    )

    repeated = FederatedAggregator(cards, strategy="mean", dp=dp).aggregate()
    np.testing.assert_array_equal(repeated.card.arrays["coef"], result.card.arrays["coef"])
    np.testing.assert_array_equal(
        repeated.card.arrays["intercept"], result.card.arrays["intercept"]
    )
    other = FederatedAggregator(
        cards, strategy="mean", dp={**dp, "seed": 14}
    ).aggregate()
    assert not np.allclose(other.card.arrays["coef"], result.card.arrays["coef"])
    plain = FederatedAggregator(cards, strategy="mean").aggregate()
    assert not np.allclose(plain.card.arrays["coef"], result.card.arrays["coef"])
    X, _ = _data(seed=10)
    assert result.estimator.predict(X).shape == (len(X),)


def test_dp_clips_each_party_and_sample_weights_raise_sensitivity():
    big = _manual_linear_card("party-a", [3.0, 4.0, 0.0, 0.0], [0.0])
    big_b = _manual_linear_card("party-b", [0.0, 0.0, 0.9, 1.2], [0.0])
    dp = {"enabled": True, "epsilon": 100.0, "delta": 1e-5, "clip_norm": 1.0, "seed": 0}
    result = FederatedAggregator([big, big_b], strategy="mean", dp=dp).aggregate()
    assert result.dp is not None
    assert result.dp["clipped_parties"] == 2
    assert result.dp["sensitivity"] == pytest.approx(1.0)
    # With epsilon=100 the noise is small, so the release stays near the clipped mean.
    norm = float(
        np.sqrt(
            np.sum(result.card.arrays["coef"] ** 2)
            + np.sum(result.card.arrays["intercept"] ** 2)
        )
    )
    assert 0.5 < norm < 1.5

    weighted = FederatedAggregator(
        [big, big_b],
        strategy="sample_weighted",
        weights={"party-a": 1.0, "party-b": 2.0},
        dp={**dp, "seed": 1},
    ).aggregate()
    assert weighted.dp is not None
    assert weighted.dp["max_weight"] == pytest.approx(2.0 / 3.0)
    assert weighted.dp["sensitivity"] == pytest.approx(2.0 * 1.0 * (2.0 / 3.0))


def test_dp_torch_state_mean_works():
    import torch
    import torch.nn as nn

    def make(seed: int) -> nn.Sequential:
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)).eval()

    cards = [
        export_model_card(
            module, feature_names=FEATURES, dtypes=["float32"] * 4, party_id=party
        )
        for party, module in (("party-a", make(1)), ("party-b", make(2)))
    ]
    dp = {"enabled": True, "epsilon": 1.0, "delta": 1e-5, "clip_norm": 1.0, "seed": 5}
    result = FederatedAggregator(cards, strategy="mean", dp=dp).aggregate()
    assert result.dp is not None and result.dp["mechanism"] == "gaussian"
    assert result.dp["n_parties"] == 2
    assert result.card.family == "torch_state"
    assert result.estimator is not None


def test_dp_refusals_matrix():
    cards = _linear_cards()
    base = {"enabled": True, "epsilon": 1.0, "delta": 1e-5, "clip_norm": 1.0, "seed": 0}
    X, y = _data(seed=3)
    trees = [
        export_model_card(
            DecisionTreeClassifier(max_depth=2, random_state=seed).fit(X, y),
            feature_names=FEATURES,
            dtypes=DTYPES,
            party_id=party,
        )
        for party, seed in (("party-a", 1), ("party-b", 2))
    ]
    with pytest.raises(AggregationError, match="not supported for strategy 'forest_union'"):
        FederatedAggregator(trees, strategy="forest_union", dp=base)
    with pytest.raises(AggregationError, match="dp.epsilon is missing"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "epsilon": None})
    with pytest.raises(AggregationError, match="dp.epsilon must be finite and positive"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "epsilon": 0.0})
    with pytest.raises(AggregationError, match="dp.delta is missing"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "delta": None})
    with pytest.raises(AggregationError, match="must be < 0.1"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "delta": 0.2})
    with pytest.raises(AggregationError, match="dp.clip_norm is missing"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "clip_norm": None})
    with pytest.raises(AggregationError, match="dp.clip_norm must be finite and positive"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "clip_norm": 0.0})
    with pytest.raises(AggregationError, match="dp.seed must be a non-negative integer"):
        FederatedAggregator(cards, strategy="mean", dp={**base, "seed": -1})
    with pytest.raises(AggregationError, match="at least two model cards"):
        FederatedAggregator(cards[:1], strategy="mean", dp=base)

    # The 1/n rule matters when n > 10 (1/n < 0.1 cap).
    many = []
    for index in range(12):
        card = _manual_linear_card(f"party-{index:02d}", [0.1, 0.2, 0.3, 0.4], [0.0])
        many.append(card)
    with pytest.raises(AggregationError, match="smaller than 1/n_parties"):
        FederatedAggregator(many, strategy="mean", dp={**base, "delta": 0.09})
