"""G4.3 encrypted federated aggregation benchmark/demo (3 silos, OpenFHE CKKS).

    env -u PYTHONPATH ./.venv/bin/python benchmarks/g43_encrypted_federation.py

Writes ``g43_encrypted_federation.json`` and a regenerated Markdown summary
``g43_encrypted_federation.md``. All numbers are measured on this host with a real
threshold OpenFHE CKKS execution (no simulation, no DP noise).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.backends import OpenFHEBackend
from hesurrogate.core.split import SplitFHEPipeline
from hesurrogate.federation import (
    EncryptedAggregate,
    EncryptedContribution,
    EncryptedFederationAggregator,
    EncryptedFederationSession,
    FederatedAggregator,
    decrypt_aggregated_parameters,
    decrypt_aggregated_predictions,
    export_model_card,
    flatten_model_card,
)

HERE = Path(__file__).resolve().parent
FEATURES = ["f0", "f1", "f2", "f3"]
DTYPES = ["float64"] * 4


def _global_data(seed: int = 7, n: int = 300):
    return make_classification(
        n_samples=n,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        class_sep=2.0,
        random_state=seed,
    )


def _partitions(X, y, n_parties: int = 3, rows: int = 60):
    order = np.random.default_rng(11).permutation(len(X))
    X_train, y_train = X[order[: rows * n_parties]], y[order[: rows * n_parties]]
    X_test, y_test = X[order[rows * n_parties :]], y[order[rows * n_parties :]]
    return [
        (
            X_train[index * rows : (index + 1) * rows],
            y_train[index * rows : (index + 1) * rows],
        )
        for index in range(n_parties)
    ], (X_test, y_test)


def _median(fn, reps: int = 5) -> float:
    values = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        values.append(time.perf_counter() - start)
    return float(sorted(values)[len(values) // 2])


def _linear_demo() -> dict:
    party_ids = ["silo-a", "silo-b", "silo-c"]
    X_all, y_all = _global_data()
    partitions, (X_test, y_test) = _partitions(X_all, y_all, len(party_ids))
    start = time.perf_counter()
    cards = []
    for party, (X, y) in zip(party_ids, partitions, strict=True):
        estimator = get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=300)
        pipeline = SplitFHEPipeline([("estimator", estimator)]).fit(X, y)
        cards.append(
            export_model_card(
                pipeline.fhe_estimator,
                feature_names=FEATURES,
                dtypes=DTYPES,
                party_id=party,
            )
        )
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    session = EncryptedFederationSession.create(
        party_ids, scheme="CKKS", batch_size=16, multiplicative_depth=1
    )
    dkg_seconds = time.perf_counter() - start
    public_context_bytes = len(session.export_public_context())
    contributions = []
    for party, card in zip(party_ids, cards, strict=True):
        contributions.append(
            EncryptedContribution.from_bytes(
                session.encrypt_parameters(party, card).to_bytes()
            )
        )
    encrypt_seconds = _median(
        lambda: session.encrypt_parameters(party_ids[0], cards[0]).to_bytes()
    )
    contribution_bytes = [len(item.to_bytes()) for item in contributions]
    weights = {"silo-a": 1.0, "silo-b": 2.0, "silo-c": 3.0}
    aggregator = EncryptedFederationAggregator(
        session.backend, session.export_public_context()
    )

    def aggregate() -> EncryptedAggregate:
        return aggregator.aggregate_parameters(contributions, weights=weights)

    start = time.perf_counter()
    aggregate_seconds = time.perf_counter() - start
    aggregate_result = aggregate()
    aggregate_seconds = _median(aggregate)
    aggregate_bytes = len(aggregate_result.to_bytes())
    aggregate_result = EncryptedAggregate.from_bytes(aggregate_result.to_bytes())

    def shares() -> list[bytes]:
        return [
            session.decryption_share(party, aggregate_result) for party in party_ids
        ]

    start = time.perf_counter()
    produced_shares = shares()
    share_seconds = time.perf_counter() - start
    share_seconds = _median(shares)
    start = time.perf_counter()
    result = decrypt_aggregated_parameters(
        session.backend,
        aggregate_result,
        {party: session.party_material(party) for party in party_ids},
    )
    decrypt_seconds = time.perf_counter() - start
    start = time.perf_counter()
    plain = FederatedAggregator(
        cards, strategy="sample_weighted", weights=weights
    ).aggregate()
    plain_seconds = time.perf_counter() - start
    plain_flat, _ = flatten_model_card(plain.card)
    coefficients_max_abs_error = float(
        np.max(np.abs(result.plaintext_vector - plain_flat))
    )
    encrypted_pred = result.estimator.predict(X_test)
    plain_pred = plain.estimator.predict(X_test)
    encrypted_accuracy = float(np.mean(encrypted_pred == y_test))
    plain_accuracy = float(np.mean(plain_pred == y_test))
    return {
        "parties": party_ids,
        "weights": weights,
        "scheme": "CKKS",
        "batch_size": 16,
        "multiplicative_depth": 1,
        "local_fit_3_silos_s": round(fit_seconds, 4),
        "dkg_s": round(dkg_seconds, 4),
        "encrypt_s": round(encrypt_seconds, 5),
        "encrypted_contribution_bytes": contribution_bytes,
        "homomorphic_aggregate_s": round(aggregate_seconds, 5),
        "aggregate_bytes": aggregate_bytes,
        "decryption_shares_s": round(share_seconds, 5),
        "collective_decrypt_and_reconstruct_s": round(decrypt_seconds, 5),
        "plaintext_aggregation_s": round(plain_seconds, 5),
        "public_context_bytes": public_context_bytes,
        "coefficients_max_abs_error": coefficients_max_abs_error,
        "encrypted_accuracy": encrypted_accuracy,
        "plaintext_accuracy": plain_accuracy,
        "accuracy_difference": encrypted_accuracy - plain_accuracy,
        "label_agreement": float(np.mean(encrypted_pred == plain_pred)),
        "dp": "none",
        "decryption_shares": len(produced_shares),
    }


def _tree_prediction_demo() -> dict:
    party_ids = ["tree-a", "tree-b", "tree-c"]
    X_all, y_all = _global_data(seed=17)
    partitions, (X_eval, y_eval) = _partitions(X_all, y_all, len(party_ids))
    start = time.perf_counter()
    probabilities = []
    for index, (X_train, y_train) in enumerate(partitions):
        tree = DecisionTreeClassifier(max_depth=2, random_state=index).fit(
            X_train, y_train
        )
        probabilities.append(tree.predict_proba(X_eval))
    fit_seconds = time.perf_counter() - start
    session = EncryptedFederationSession.create(
        party_ids, scheme="CKKS", batch_size=16, multiplicative_depth=1
    )
    contributions = [
        EncryptedContribution.from_bytes(
            session.encrypt_predictions(
                party, probs, model_family="DecisionTreeClassifier"
            ).to_bytes()
        )
        for party, probs in zip(party_ids, probabilities, strict=True)
    ]
    weights = {"tree-a": 2.0, "tree-b": 1.0, "tree-c": 1.0}
    aggregator = session.make_aggregator()
    aggregate = aggregator.aggregate_predictions(contributions, weights=weights)
    aggregate = EncryptedAggregate.from_bytes(aggregate.to_bytes())
    decrypted = decrypt_aggregated_predictions(
        session.backend,
        aggregate,
        {party: session.party_material(party) for party in party_ids},
    )
    normalized = np.array([2.0, 1.0, 1.0]) / 4.0
    expected = sum(
        weight * probs
        for weight, probs in zip(normalized, probabilities, strict=True)
    )
    return {
        "parties": party_ids,
        "weights": weights,
        "scheme": "CKKS",
        "local_fit_3_silos_s": round(fit_seconds, 4),
        "prediction_shape": list(decrypted.shape),
        "max_abs_probability_error": float(np.max(np.abs(decrypted - expected))),
        "encrypted_accuracy": float(np.mean(np.argmax(decrypted, axis=1) == y_eval)),
        "plaintext_accuracy": float(np.mean(np.argmax(expected, axis=1) == y_eval)),
        "label_agreement": float(
            np.mean(np.argmax(decrypted, axis=1) == np.argmax(expected, axis=1))
        ),
        "dp": "none",
    }


def main() -> None:
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": "openfhe",
        "openfhe_available": OpenFHEBackend.is_available(),
        "linear_parameter_aggregation": _linear_demo(),
        "tree_prediction_aggregation": _tree_prediction_demo(),
    }
    report["all_accuracy_differences_zero"] = (
        report["linear_parameter_aggregation"]["accuracy_difference"] == 0.0
        and report["tree_prediction_aggregation"]["encrypted_accuracy"]
        == report["tree_prediction_aggregation"]["plaintext_accuracy"]
    )
    (HERE / "g43_encrypted_federation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    linear = report["linear_parameter_aggregation"]
    tree = report["tree_prediction_aggregation"]
    markdown = "\n".join(
        [
            "# G4.3 encrypted federated aggregation — measured snapshot",
            "",
            "OpenFHE threshold CKKS, 3 silos, real encrypted execution (no simulation, no DP).",
            "",
            "| Measurement | Value |",
            "| :--- | :---: |",
            f"| 3-silo DKG key generation | {linear['dkg_s']} s |",
            f"| 3 local HESurrogate logistic fits | {linear['local_fit_3_silos_s']} s |",
            f"| encrypt one 5-parameter vector | {linear['encrypt_s']} s |",
            f"| homomorphic weighted aggregation | {linear['homomorphic_aggregate_s']} s |",
            f"| 3 decryption shares | {linear['decryption_shares_s']} s |",
            "| collective decrypt + reconstruct | "
            f"{linear['collective_decrypt_and_reconstruct_s']} s |",
            "| plaintext weighted aggregation (reference) | "
            f"{linear['plaintext_aggregation_s']} s |",
            f"| public context | {linear['public_context_bytes']:,} B |",
            f"| aggregate ciphertext envelope | {linear['aggregate_bytes']:,} B |",
            "| max abs coefficient error vs plaintext | "
            f"{linear['coefficients_max_abs_error']:.3e} |",
            "| accuracy (encrypted / plaintext) | "
            f"{linear['encrypted_accuracy']:.4f} / {linear['plaintext_accuracy']:.4f} |",
            f"| label agreement | {linear['label_agreement']:.4f} |",
            "| tree 3-silo prediction max abs error | "
            f"{tree['max_abs_probability_error']:.3e} |",
            "| tree accuracy (encrypted / plaintext) | "
            f"{tree['encrypted_accuracy']:.4f} / {tree['plaintext_accuracy']:.4f} |",
            f"| tree label agreement | {tree['label_agreement']:.4f} |",
            f"| zero DP accuracy degradation | {report['all_accuracy_differences_zero']} |",
            "",
        ]
    )
    (HERE / "g43_encrypted_federation.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
