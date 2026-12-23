"""Plaintext federated aggregation of party model cards (plan F2).

Side of the FHE boundary: **coordinator**, plaintext. Parties send model state as
:class:`~hesurrogate.federation.model_card.ModelCard`s; this module merges them into one
estimator. Nothing here imports ``concrete`` or ``torch`` at module scope — the rebuilt
estimators come from :mod:`hesurrogate.federation.adapters`, whose FHE backend imports are
lazy.

Strategies (v1):

``mean``
    Uniform parameter average for ``linear`` and ``torch_state`` cards of the same family,
    task and shape. Class labels must be identical and are not averaged.
``sample_weighted``
    The same average with coordinator-declared ``weights`` keyed by ``party_id`` (positive,
    finite, normalised to sum to one).
``forest_union``
    Concatenate the trees of every ``tree`` card into one random forest — the only
    FHE-compilable "unified" form for trees. Tree counts add; depths may differ. Feature
    schema, task and classes must match.

The schema gate requires every card to declare the same ordered ``feature_names`` and
``dtypes``; any mismatch raises :class:`AggregationError` listing the differences. Parties
must be unique (``party_id``), so weights and provenance are unambiguous. Non-DP paths use no
randomness and sort parties by ``party_id``.

Preprocessor identity (plan F2.2): the shared client preprocessor is never fitted implicitly on
party data. :func:`identity_preprocessor_sha256` and :func:`preprocessor_sha256` define the
two digest schemes a coordinator can compare against the optional ``preprocessor_sha256`` each
card declares; :func:`check_preprocessor_match` refuses a mismatch.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .adapters import card_to_estimator
from .dp import DpError, privatise_average
from .model_card import ModelCard, validate_model_card

__all__ = [
    "AggregationError",
    "PREPROCESSOR_SCHEME",
    "AggregationResult",
    "FederatedAggregator",
    "schema_sha256",
    "identity_preprocessor_sha256",
    "preprocessor_sha256",
    "check_preprocessor_match",
    "STRATEGIES",
]

STRATEGIES = ("mean", "sample_weighted", "forest_union")
PREPROCESSOR_SCHEME = "hesurrogate-federation-preprocessor-v1"
_AVERAGED_FAMILIES = ("linear", "torch_state")


class AggregationError(ValueError):
    """A refused aggregation (schema, strategy, weights, family or determinism gate)."""


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def schema_sha256(feature_names: list[str], dtypes: list[str]) -> str:
    """SHA-256 of the ordered feature schema (names and dtypes), lower-case hex."""
    return hashlib.sha256(
        _canonical_bytes({"feature_names": list(feature_names), "dtypes": list(dtypes)})
    ).hexdigest()


def identity_preprocessor_sha256(feature_names: list[str], dtypes: list[str]) -> str:
    """Digest for the declared ``identity`` preprocessor (parties already emit model inputs)."""
    return hashlib.sha256(
        _canonical_bytes(
            {
                "scheme": PREPROCESSOR_SCHEME,
                "kind": "identity",
                "feature_names": list(feature_names),
                "dtypes": list(dtypes),
            }
        )
    ).hexdigest()


def preprocessor_sha256(preprocessor: Any) -> str:
    """Digest of a fitted scikit-learn transformer or ``Pipeline``.

    Defined as SHA-256 over ``b"<scheme>:fitted:<ClassName>:" + pickle.dumps(obj, protocol=4)``
    so a client holding the same fitted object computes the same value. Deterministic within
    the pinned scikit-learn/numpy environment.
    """
    class_name = type(preprocessor).__name__
    blob = pickle.dumps(preprocessor, protocol=4)
    prefix = f"{PREPROCESSOR_SCHEME}:fitted:{class_name}:".encode()
    return hashlib.sha256(prefix + blob).hexdigest()


def check_preprocessor_match(
    cards: list[ModelCard], *, preprocessor_sha256: str
) -> dict[str, Any]:
    """Refuse when any card that declares expectations disagrees with the chosen preprocessor.

    Side of the FHE boundary: **coordinator**, plaintext.

    Args:
        cards: Cards entering the aggregation.
        preprocessor_sha256: Digest of the shared client preprocessor the coordinator will
            use (see :func:`identity_preprocessor_sha256` / :func:`preprocessor_sha256`).

    Returns:
        ``{"preprocessor_sha256": ..., "declared_by": [...], "undeclared": [...]}``.

    Raises:
        AggregationError: A card declares a different ``preprocessor_sha256``.
    """
    if not isinstance(preprocessor_sha256, str) or len(preprocessor_sha256) != 64:
        raise AggregationError(
            "the coordinator's preprocessor_sha256 must be a 64-character hex digest"
        )
    mismatches: list[str] = []
    declared: list[str] = []
    undeclared: list[str] = []
    for card in cards:
        if card.preprocessor_sha256 is None:
            undeclared.append(card.party_id)
            continue
        declared.append(card.party_id)
        if card.preprocessor_sha256 != preprocessor_sha256:
            mismatches.append(
                f"party {card.party_id!r} declared preprocessor_sha256 "
                f"{card.preprocessor_sha256} but the chosen preprocessor hashes to "
                f"{preprocessor_sha256}"
            )
    if mismatches:
        raise AggregationError(
            "preprocessor_sha256 mismatch — the cards expect a different shared client "
            "preprocessor: " + "; ".join(mismatches)
        )
    return {
        "preprocessor_sha256": preprocessor_sha256,
        "declared_by": declared,
        "undeclared": undeclared,
    }


@dataclass
class AggregationResult:
    """Result of one aggregation.

    Attributes:
        estimator: Rebuilt plain estimator (scikit-learn or torch module) for the merged
            model.
        card: The aggregated :class:`ModelCard` (same format as a party card; one tree card
            per union constituent or one averaged parameter card).
        strategy: Strategy that produced the result.
        party_ids: Contributing party ids, sorted.
        weights: Normalised party weights aligned with ``party_ids``, or ``None`` for
            ``forest_union``.
        schema_sha256: Digest of the shared feature schema.
        details: Strategy-specific metadata (tree counts per party, ...).
        dp: DP provenance block when DP was applied, else ``None`` (provenance records
            ``"none"``).
    """

    estimator: Any
    card: ModelCard
    strategy: str
    party_ids: list[str]
    weights: list[float] | None
    schema_sha256: str
    details: dict[str, Any] = field(default_factory=dict)
    dp: dict[str, Any] | None = None

    @property
    def family(self) -> str:
        """Family of the aggregated card."""
        return self.card.family


class FederatedAggregator:
    """Merge two or more party :class:`ModelCard` instances into one estimator.

    Side of the FHE boundary: **coordinator**, plaintext. Deterministic: cards are processed
    in ``party_id`` order and no random number generator is used.

    Args:
        cards: Party model cards (at least two).
        strategy: ``mean``, ``sample_weighted`` or ``forest_union``.
        weights: Required for ``sample_weighted`` only; mapping ``party_id -> positive
            weight``. Normalised to sum to one.
        dp: Optional opt-in differential privacy block: ``{"enabled": true, "epsilon":
            float, "delta": float, "clip_norm": float, "seed": int | null}``. Only linear /
            torch_state averages are supported; ``forest_union`` refuses DP.

    Raises:
        AggregationError: On a schema mismatch, an unsupported strategy/family combination,
            duplicate party ids, invalid weights, or an invalid/unsupported DP request.
    """

    def __init__(
        self,
        cards: list[ModelCard],
        *,
        strategy: str = "mean",
        weights: dict[str, float] | None = None,
        dp: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(cards, list) or not cards:
            raise AggregationError("cards must be a non-empty list of ModelCard objects")
        if len(cards) < 2:
            raise AggregationError(
                "at least two model cards are required for aggregation; nothing to aggregate"
            )
        for card in cards:
            if not isinstance(card, ModelCard):
                raise AggregationError(
                    f"expected ModelCard objects, got {type(card).__name__}"
                )
            validate_model_card(card)
        if strategy not in STRATEGIES:
            raise AggregationError(
                f"unknown strategy {strategy!r}; choose one of {list(STRATEGIES)}"
            )
        ordered = sorted(cards, key=lambda card: card.party_id)
        seen: set[str] = set()
        for card in ordered:
            if card.party_id in seen:
                raise AggregationError(
                    f"duplicate party_id {card.party_id!r}: party ids must be unique so "
                    "weights and provenance are unambiguous"
                )
            seen.add(card.party_id)

        first = ordered[0]
        differences: list[str] = []
        for card in ordered[1:]:
            if card.feature_names != first.feature_names:
                differences.append(
                    f"party {card.party_id!r} feature_names {card.feature_names} != "
                    f"party {first.party_id!r} feature_names {first.feature_names}"
                )
            if card.dtypes != first.dtypes:
                differences.append(
                    f"party {card.party_id!r} dtypes {card.dtypes} != "
                    f"party {first.party_id!r} dtypes {first.dtypes}"
                )
        if differences:
            raise AggregationError("feature schema mismatch: " + "; ".join(differences))

        self.cards = ordered
        self.strategy = strategy
        self.party_ids = [card.party_id for card in ordered]
        self.schema_sha256 = schema_sha256(first.feature_names, first.dtypes)
        families = {card.family for card in ordered}
        if strategy in ("mean", "sample_weighted"):
            if len(families) != 1 or families - set(_AVERAGED_FAMILIES):
                raise AggregationError(
                    f"strategy {strategy!r} averages parameters of one family "
                    f"({list(_AVERAGED_FAMILIES)}); got families {sorted(families)}"
                    + (" — use 'forest_union' for tree cards" if "tree" in families else "")
                )
        elif families != {"tree"}:
            culprit = next(card for card in ordered if card.family != "tree")
            raise AggregationError(
                f"strategy 'forest_union' requires tree cards; party {culprit.party_id!r} is "
                f"family {culprit.family!r}"
            )
        self._weights = self._resolve_weights(weights)
        self._dp = self._resolve_dp(dp)

    def _resolve_weights(self, weights: dict[str, float] | None) -> list[float] | None:
        if self.strategy == "sample_weighted":
            if not isinstance(weights, dict) or not weights:
                raise AggregationError(
                    "strategy 'sample_weighted' needs weights as a mapping "
                    "party_id -> positive float"
                )
            missing = sorted(set(self.party_ids) - set(weights))
            extra = sorted(set(weights) - set(self.party_ids))
            if missing or extra:
                raise AggregationError(
                    f"weights must cover exactly the aggregation parties; missing={missing} "
                    f"unknown={extra}"
                )
            values: list[float] = []
            for party_id in self.party_ids:
                value = weights[party_id]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise AggregationError(
                        f"weight for party {party_id!r} must be a number, got {value!r}"
                    )
                number = float(value)
                if not np.isfinite(number) or number <= 0:
                    raise AggregationError(
                        f"weight for party {party_id!r} must be finite and positive, got {value!r}"
                    )
                values.append(number)
            total = sum(values)
            return [value / total for value in values]
        if weights is not None:
            raise AggregationError(
                f"weights are only used by strategy 'sample_weighted'; strategy "
                f"{self.strategy!r} does not take weights"
            )
        return None

    def _resolve_dp(self, dp: dict[str, Any] | None) -> dict[str, Any] | None:
        if dp is None:
            return None
        if not isinstance(dp, dict):
            raise AggregationError("dp must be an object or null")
        if not dp.get("enabled", False):
            return None
        if self.strategy == "forest_union":
            raise AggregationError(
                "DP is not supported for strategy 'forest_union' in v1: no DP tree "
                "mechanism is implemented"
            )
        n_parties = len(self.cards)
        epsilon = dp.get("epsilon")
        if epsilon is None:
            raise AggregationError("dp.enabled is true but dp.epsilon is missing")
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(float(epsilon))
            or float(epsilon) <= 0
        ):
            raise AggregationError(
                f"dp.epsilon must be finite and positive, got {epsilon!r}"
            )
        delta = dp.get("delta")
        if delta is None:
            raise AggregationError("dp.enabled is true but dp.delta is missing")
        if (
            isinstance(delta, bool)
            or not isinstance(delta, (int, float))
            or not math.isfinite(float(delta))
            or float(delta) <= 0
        ):
            raise AggregationError(f"dp.delta must be finite and positive, got {delta!r}")
        delta_value = float(delta)
        if delta_value >= 0.1:
            raise AggregationError(
                f"dp.delta={delta_value} must be < 0.1; larger delta is not a meaningful "
                "privacy parameter"
            )
        if delta_value >= 1.0 / n_parties:
            raise AggregationError(
                f"dp.delta={delta_value} must be smaller than 1/n_parties "
                f"({1.0 / n_parties:.6g} for {n_parties} parties)"
            )
        clip_norm = dp.get("clip_norm")
        if clip_norm is None:
            raise AggregationError("dp.enabled is true but dp.clip_norm is missing")
        if (
            isinstance(clip_norm, bool)
            or not isinstance(clip_norm, (int, float))
            or not math.isfinite(float(clip_norm))
            or float(clip_norm) <= 0
        ):
            raise AggregationError(
                f"dp.clip_norm must be finite and positive, got {clip_norm!r}"
            )
        seed = dp.get("seed")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            raise AggregationError(
                f"dp.seed must be a non-negative integer or null, got {seed!r}"
            )
        return {
            "enabled": True,
            "epsilon": float(epsilon),
            "delta": delta_value,
            "clip_norm": float(clip_norm),
            "seed": seed,
        }

    def _privatise(
        self, parties: list[dict[str, np.ndarray]], weights: list[float]
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        assert self._dp is not None
        try:
            return privatise_average(
                parties,
                weights,
                epsilon=self._dp["epsilon"],
                delta=self._dp["delta"],
                clip_norm=self._dp["clip_norm"],
                seed=self._dp["seed"],
            )
        except DpError as error:
            raise AggregationError(f"DP refused: {error}") from error

    def aggregate(self) -> AggregationResult:
        """Build the merged estimator and its aggregated model card."""
        if self.strategy == "forest_union":
            return self._aggregate_forest_union()
        return self._aggregate_average()

    # ----------------------------------------------------------------- averaging
    def _aggregate_average(self) -> AggregationResult:
        families = {card.family for card in self.cards}
        if families - set(_AVERAGED_FAMILIES) or len(families) != 1:
            raise AggregationError(
                f"strategy {self.strategy!r} averages parameters of one family "
                f"({list(_AVERAGED_FAMILIES)}); got families {sorted(families)}"
                + (" — use 'forest_union' for tree cards" if "tree" in families else "")
            )
        family = self.cards[0].family
        n_parties = len(self.cards)
        if self._weights is None:
            weights = [1.0 / n_parties] * n_parties
        else:
            weights = list(self._weights)
        if family == "linear":
            return self._aggregate_linear(weights)
        return self._aggregate_torch(weights)

    def _aggregate_linear(self, weights: list[float]) -> AggregationResult:
        tasks = {card.hyperparams.get("task") for card in self.cards}
        if len(tasks) != 1 or not tasks <= {"classifier", "regressor"}:
            raise AggregationError(
                f"linear cards must share one task ('classifier' or 'regressor'); got {tasks}"
            )
        task = tasks.pop()
        first = self.cards[0]
        coef_shape = first.arrays["coef"].shape
        intercept_shape = first.arrays["intercept"].shape
        for card in self.cards[1:]:
            if card.arrays["coef"].shape != coef_shape:
                raise AggregationError(
                    f"party {card.party_id!r} coef shape {card.arrays['coef'].shape} does not "
                    f"match party {first.party_id!r} coef shape {coef_shape}"
                )
            if card.arrays["intercept"].shape != intercept_shape:
                raise AggregationError(
                    f"party {card.party_id!r} intercept shape "
                    f"{card.arrays['intercept'].shape} does not match "
                    f"{intercept_shape}"
                )
        arrays: dict[str, np.ndarray] = {}
        dp_block: dict[str, Any] | None = None
        if self._dp is not None:
            parties = [
                {"coef": card.arrays["coef"], "intercept": card.arrays["intercept"]}
                for card in self.cards
            ]
            noisy, dp_block = self._privatise(parties, weights)
            arrays["coef"] = np.asarray(noisy["coef"], dtype=float)
            arrays["intercept"] = np.asarray(noisy["intercept"], dtype=float)
        else:
            coef = np.zeros(coef_shape, dtype=float)
            intercept = np.zeros(intercept_shape, dtype=float)
            for card, weight in zip(self.cards, weights, strict=True):
                coef = coef + weight * card.arrays["coef"]
                intercept = intercept + weight * card.arrays["intercept"]
            arrays["coef"] = coef
            arrays["intercept"] = intercept
        if task == "classifier":
            classes = self.cards[0].arrays["classes"]
            for card in self.cards[1:]:
                if not np.array_equal(card.arrays["classes"], classes):
                    raise AggregationError(
                        f"party {card.party_id!r} classes {card.arrays['classes'].tolist()} "
                        f"differ from party {first.party_id!r} classes "
                        f"{classes.tolist()}; averaged parameters need identical labels"
                    )
            arrays["classes"] = classes.copy()
        hyperparams = {
            "task": task,
            "estimator": f"federated_{self.strategy}",
            "n_parties": len(self.cards),
            "weights": {
                party_id: weight
                for party_id, weight in zip(self.party_ids, weights, strict=True)
            },
        }
        card = self._aggregated_card("linear", arrays, hyperparams)
        return AggregationResult(
            estimator=card_to_estimator(card),
            card=card,
            strategy=self.strategy,
            party_ids=list(self.party_ids),
            weights=list(weights),
            schema_sha256=self.schema_sha256,
            details={
                "family": "linear",
                "task": task,
                **({"dp": dp_block} if dp_block else {}),
            },
            dp=dp_block,
        )

    def _aggregate_torch(self, weights: list[float]) -> AggregationResult:
        first = self.cards[0]
        architecture = first.hyperparams.get("architecture")
        keys = set(first.arrays)
        for card in self.cards[1:]:
            if card.hyperparams.get("architecture") != architecture:
                raise AggregationError(
                    f"party {card.party_id!r} architecture differs from party "
                    f"{first.party_id!r}; torch_state averaging needs identical architectures"
                )
            if set(card.arrays) != keys:
                raise AggregationError(
                    f"party {card.party_id!r} state-dict keys differ from party "
                    f"{first.party_id!r}"
                )
            for key in keys:
                if card.arrays[key].shape != first.arrays[key].shape:
                    raise AggregationError(
                        f"party {card.party_id!r} array {key!r} shape "
                        f"{card.arrays[key].shape} != {first.arrays[key].shape}"
                    )
        averaged: dict[str, np.ndarray] = {}
        dp_block: dict[str, Any] | None = None
        if self._dp is not None:
            parties = [
                {key: card.arrays[key] for key in sorted(keys)} for card in self.cards
            ]
            noisy, dp_block = self._privatise(parties, weights)
            averaged = {key: noisy[key] for key in sorted(keys)}
        else:
            for key in sorted(keys):
                total = np.zeros(first.arrays[key].shape, dtype=float)
                for card, weight in zip(self.cards, weights, strict=True):
                    total = total + weight * np.asarray(card.arrays[key], dtype=float)
                averaged[key] = total.astype(first.arrays[key].dtype, copy=False)
        hyperparams = {
            "estimator": f"federated_{self.strategy}",
            "architecture": architecture,
            "n_parties": len(self.cards),
            "weights": {
                party_id: weight
                for party_id, weight in zip(self.party_ids, weights, strict=True)
            },
        }
        card = self._aggregated_card("torch_state", averaged, hyperparams)
        return AggregationResult(
            estimator=card_to_estimator(card),
            card=card,
            strategy=self.strategy,
            party_ids=list(self.party_ids),
            weights=list(weights),
            schema_sha256=self.schema_sha256,
            details={
                "family": "torch_state",
                **({"dp": dp_block} if dp_block else {}),
            },
            dp=dp_block,
        )

    # -------------------------------------------------------------- forest union
    def _aggregate_forest_union(self) -> AggregationResult:
        for card in self.cards:
            if card.family != "tree":
                raise AggregationError(
                    f"strategy 'forest_union' requires tree cards; party {card.party_id!r} is "
                    f"family {card.family!r}"
                )
        tasks = {card.hyperparams.get("task") for card in self.cards}
        if len(tasks) != 1 or not tasks <= {"classifier", "regressor"}:
            raise AggregationError(
                f"tree cards must share one task ('classifier' or 'regressor'); got {tasks}"
            )
        task = tasks.pop()
        first = self.cards[0]
        classes = first.arrays.get("classes")
        if task == "classifier":
            for card in self.cards[1:]:
                if not np.array_equal(card.arrays["classes"], classes):
                    raise AggregationError(
                        f"party {card.party_id!r} classes differ from party "
                        f"{first.party_id!r}; a forest union needs identical labels"
                    )
        arrays: dict[str, np.ndarray] = {}
        trees_by_party: dict[str, int] = {}
        index = 0
        for card in self.cards:
            n_trees = int(card.hyperparams.get("n_trees", 1))
            trees_by_party[card.party_id] = n_trees
            for source in range(n_trees):
                source_prefix = f"tree.{source}."
                target_prefix = f"tree.{index}."
                for name, array in card.arrays.items():
                    if name.startswith(source_prefix):
                        suffix = name[len(source_prefix) :]
                        arrays[target_prefix + suffix] = np.array(array, copy=True)
                index += 1
        if task == "classifier":
            arrays["classes"] = classes.copy()
        hyperparams = {
            "task": task,
            "estimator": "federated_forest_union",
            "n_trees": index,
            "n_outputs": 1,
            "n_trees_by_party": trees_by_party,
            "n_parties": len(self.cards),
        }
        card = self._aggregated_card("tree", arrays, hyperparams)
        return AggregationResult(
            estimator=card_to_estimator(card),
            card=card,
            strategy=self.strategy,
            party_ids=list(self.party_ids),
            weights=None,
            schema_sha256=self.schema_sha256,
            details={"family": "tree", "n_trees": index, "n_trees_by_party": trees_by_party},
        )

    def _aggregated_card(
        self, family: str, arrays: dict[str, np.ndarray], hyperparams: dict[str, Any]
    ) -> ModelCard:
        first = self.cards[0]
        created_at = max(card.created_at for card in self.cards)
        return ModelCard(
            family=family,
            feature_names=list(first.feature_names),
            dtypes=list(first.dtypes),
            hyperparams=hyperparams,
            arrays=arrays,
            party_id="federated",
            created_at=created_at,
        )
