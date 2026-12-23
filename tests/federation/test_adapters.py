"""F1.2: export/import adapters for linear, tree, forest and plain torch state dicts."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from hesurrogate.federation import (
    ModelCard,
    ModelCardError,
    card_to_estimator,
    card_to_fhe_estimator,
    export_model_card,
    save_model_card,
)

FEATURES = ["f0", "f1", "f2", "f3"]
DTYPES = ["float64"] * 4


def _classification_data(seed: int = 0):
    X, y = make_classification(
        n_samples=80,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=2.0,
        random_state=seed,
    )
    return X, y


def test_linear_classifier_round_trip_rebuilds_predictions():
    X, y = _classification_data(1)
    estimator = LogisticRegression(max_iter=500).fit(X, y)
    card = export_model_card(
        estimator,
        feature_names=FEATURES,
        dtypes=DTYPES,
        party_id="party-linear",
        preprocessor_sha256="b" * 64,
    )
    assert card.family == "linear"
    assert card.hyperparams["task"] == "classifier"
    np.testing.assert_array_equal(card.arrays["coef"], estimator.coef_)
    np.testing.assert_array_equal(card.arrays["classes"], estimator.classes_)

    rebuilt = card_to_estimator(card)
    np.testing.assert_array_equal(rebuilt.predict(X), estimator.predict(X))
    np.testing.assert_allclose(rebuilt.predict_proba(X), estimator.predict_proba(X), atol=1e-12)


def test_linear_regressor_round_trip():
    X, y = make_regression(n_samples=60, n_features=4, noise=0.1, random_state=3)
    estimator = LinearRegression().fit(X, y)
    card = export_model_card(
        estimator, feature_names=FEATURES, dtypes=DTYPES, party_id="party-reg"
    )
    assert card.hyperparams["task"] == "regressor"
    rebuilt = card_to_estimator(card)
    np.testing.assert_allclose(rebuilt.predict(X), estimator.predict(X), atol=1e-12)


def test_tree_round_trip_rebuilds_the_structural_tree(tmp_path):
    X, y = _classification_data(2)
    estimator = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    card = export_model_card(estimator, feature_names=FEATURES, dtypes=DTYPES, party_id="p")
    path = save_model_card(tmp_path / "tree.modelcard", card)
    from hesurrogate.federation import load_model_card

    loaded = load_model_card(path)
    assert loaded.family == "tree"
    assert loaded.hyperparams["n_trees"] == 1
    rebuilt = card_to_estimator(loaded)
    np.testing.assert_array_equal(rebuilt.predict(X), estimator.predict(X))
    np.testing.assert_allclose(rebuilt.predict_proba(X), estimator.predict_proba(X), atol=1e-12)
    assert rebuilt.tree_.node_count == estimator.tree_.node_count


def test_forest_round_trip(tmp_path):
    X, y = _classification_data(4)
    estimator = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0).fit(X, y)
    card = export_model_card(estimator, feature_names=FEATURES, dtypes=DTYPES, party_id="p")
    assert card.hyperparams["n_trees"] == 3
    rebuilt = card_to_estimator(card)
    np.testing.assert_array_equal(rebuilt.predict(X), estimator.predict(X))


def test_card_to_fhe_estimator_uses_from_sklearn_model():
    X, y = _classification_data(5)
    estimator = LogisticRegression(max_iter=500).fit(X, y)
    card = export_model_card(estimator, feature_names=FEATURES, dtypes=DTYPES, party_id="p")
    fhe = card_to_fhe_estimator(card, X, n_bits=4)
    assert type(fhe).__name__ == "LogisticRegression"
    assert fhe.is_fitted
    # Quantised plaintext path (not compiled yet): shape is all this test asserts.
    assert np.asarray(fhe.predict(X[:5], fhe="disable")).shape == (5,)

    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    tree_card = export_model_card(tree, feature_names=FEATURES, dtypes=DTYPES, party_id="p")
    tree_fhe = card_to_fhe_estimator(tree_card, X, n_bits=4)
    assert type(tree_fhe).__name__ == "DecisionTreeClassifier"
    assert tree_fhe.is_fitted


@pytest.mark.fhe_compile
def test_card_to_fhe_estimator_compiles_and_simulates():
    X, y = _classification_data(8)
    estimator = LogisticRegression(max_iter=500).fit(X, y)
    card = export_model_card(estimator, feature_names=FEATURES, dtypes=DTYPES, party_id="p")
    fhe = card_to_fhe_estimator(card, X, n_bits=4)
    fhe.compile(X)
    assert np.asarray(fhe.predict(X[:5], fhe="simulate")).shape == (5,)


def test_torch_state_round_trip_and_brevitas_refusal():
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    module = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)).eval()
    X = torch.randn(5, 4)
    with torch.no_grad():
        expected = module(X).numpy()

    card = export_model_card(
        module, feature_names=FEATURES, dtypes=["float32"] * 4, party_id="party-torch"
    )
    assert card.family == "torch_state"
    assert [layer["type"] for layer in card.hyperparams["architecture"]] == [
        "Linear",
        "ReLU",
        "Linear",
    ]
    rebuilt = card_to_estimator(card)
    with torch.no_grad():
        actual = rebuilt(X).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-7)

    with pytest.raises(ModelCardError, match="torch_state.*linear/tree|linear/tree cards only"):
        card_to_fhe_estimator(card, np.zeros((5, 4)))

    class BrevitasFake(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 2)

        def forward(self, x):  # pragma: no cover - refused before any forward
            return self.linear(x)

    BrevitasFake.__module__ = "brevitas.nn"
    with pytest.raises(ModelCardError, match="Brevitas modules cannot be exported"):
        export_model_card(
            BrevitasFake(), feature_names=FEATURES, dtypes=DTYPES, party_id="party-brevitas"
        )


def test_unsupported_estimator_and_schema_dtype_are_refused():
    X, y = _classification_data(6)
    estimator = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    with pytest.raises(ModelCardError, match="unsupported estimator"):
        export_model_card(estimator, feature_names=FEATURES, dtypes=DTYPES, party_id="p")

    lr = LogisticRegression(max_iter=300).fit(X, y)
    card = export_model_card(lr, feature_names=FEATURES, dtypes=DTYPES, party_id="p")
    with pytest.raises(ModelCardError, match="one entry per feature_name"):
        ModelCard(
            family=card.family,
            feature_names=card.feature_names,
            dtypes=DTYPES[:2],
            hyperparams=card.hyperparams,
            arrays=card.arrays,
            party_id=card.party_id,
        )
    with pytest.raises(ModelCardError, match="plain numeric dtype"):
        ModelCard(
            family=card.family,
            feature_names=card.feature_names,
            dtypes=["<U5", "float64", "float64", "float64"],
            hyperparams=card.hyperparams,
            arrays=card.arrays,
            party_id=card.party_id,
        )
