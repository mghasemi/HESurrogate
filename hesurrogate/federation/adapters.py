"""Export fitted estimators to :class:`ModelCard` and rebuild them for compilation.

Side of the FHE boundary: **client / coordinator, plaintext**. ``concrete`` is imported only
inside :func:`card_to_fhe_estimator` and ``torch`` only inside the ``torch_state`` helpers, so
``import hesurrogate.federation`` stays free of the FHE backend.

Supported families (v1):

``linear``
    Estimators with ``coef_`` and ``intercept_`` (logistic/linear/ridge/...). A classifier
    records ``classes_``; a regressor is single-output. :func:`card_to_estimator` rebuilds a
    plain scikit-learn ``LogisticRegression`` / ``LinearRegression`` with the stored parameters.
``tree``
    A ``DecisionTree*`` (one tree) or ``RandomForest*`` (``n_trees`` of them) exported
    structurally as node arrays — no sklearn pickle. :func:`card_to_estimator` rebuilds a
    fitted ``DecisionTree*`` / ``RandomForest*`` by writing the tree state.
``torch_state``
    A plain ``torch.nn.Sequential`` of ``Linear``/``ReLU`` layers, exported as a state dict plus
    an architecture descriptor. Brevitas modules are refused: the adapter persistence gap
    (Brevitas 0.10.2's ``UpdateStateDictImpl``) is recorded and not fixed here.

:func:`card_to_fhe_estimator` converts a rebuilt linear/tree estimator into a fitted Concrete ML
wrapper with ``from_sklearn_model(estimator, X, n_bits=...)``. Quantisation can change labels
relative to the float model — that is a property of the compiled circuit, not a round-trip bug.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np

from .model_card import ModelCard, ModelCardError, validate_model_card

__all__ = [
    "export_model_card",
    "card_to_estimator",
    "card_to_fhe_estimator",
]

_TREE_ARRAY_SUFFIXES = (
    "children_left",
    "children_right",
    "feature",
    "threshold",
    "impurity",
    "n_node_samples",
    "weighted_n_node_samples",
    "value",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _unwrap_estimator(estimator: Any) -> Any:
    """Return the underlying scikit-learn estimator of a Concrete ML wrapper."""
    inner = getattr(estimator, "sklearn_model", None)
    if inner is not None and not callable(inner):
        return inner
    return estimator


def _module_family_names(estimator: Any) -> list[str]:
    return [f"{cls.__module__}.{cls.__name__}" for cls in type(estimator).__mro__]


def _looks_like_torch_module(estimator: Any) -> bool:
    return hasattr(estimator, "state_dict") and hasattr(estimator, "named_parameters") and any(
        cls.__module__.split(".")[0] == "torch" for cls in type(estimator).__mro__
    )


def _refuse_brevitas(estimator: Any) -> None:
    names = _module_family_names(estimator)
    if any("brevitas" in name.lower() for name in names) or "brevitas" in (
        type(estimator).__name__.lower()
    ):
        raise ModelCardError(
            "Brevitas modules cannot be exported as a model card: Hesurrogate cannot persist a "
            "trained Brevitas adapter on Brevitas 0.10.2 (UpdateStateDictImpl; recorded gap "
            "from Phase 8). Export a plain torch module / state dict as torch_state, or wait "
            "for the state-dict persistence path."
        )


def export_model_card(
    estimator: Any,
    *,
    feature_names: list[str],
    dtypes: list[str],
    party_id: str,
    hyperparams: dict[str, Any] | None = None,
    preprocessor_sha256: str | None = None,
    created_at: str | None = None,
) -> ModelCard:
    """Export a fitted local model to a :class:`ModelCard`.

    Side of the FHE boundary: **client**, plaintext. The estimator is the party's own fitted
    model (plain scikit-learn, a Concrete ML wrapper, or a plain ``torch.nn.Sequential``).

    Args:
        estimator: Fitted estimator to export.
        feature_names: Ordered input feature names; the order is significant.
        dtypes: Per-feature dtype strings.
        party_id: Identifier of the contributing party.
        hyperparams: Extra JSON-safe metadata merged over the detected fields.
        preprocessor_sha256: Optional SHA-256 of the shared client preprocessor.
        created_at: Optional ISO-8601 timestamp (defaults to now).

    Returns:
        A validated :class:`ModelCard`.

    Raises:
        ModelCardError: For an unsupported estimator, a Brevitas module, or invalid metadata.
    """
    if _looks_like_torch_module(estimator):
        _refuse_brevitas(estimator)
        arrays, architecture = _export_torch_state(estimator)
        family = "torch_state"
        meta: dict[str, Any] = {
            "estimator": type(estimator).__name__,
            "architecture": architecture,
        }
    else:
        source = _unwrap_estimator(estimator)
        if hasattr(source, "tree_") or hasattr(source, "estimators_"):
            family = "tree"
            arrays, meta = _export_tree(source)
        elif hasattr(source, "coef_") and hasattr(source, "intercept_"):
            family = "linear"
            arrays, meta = _export_linear(source)
        else:
            raise ModelCardError(
                f"unsupported estimator {type(estimator).__name__}: model cards v1 accept "
                "linear (coef_/intercept_), tree (DecisionTree/RandomForest) and plain "
                "torch.nn.Sequential modules"
            )
    merged = {**meta, **(hyperparams or {})}
    return ModelCard(
        family=family,
        feature_names=list(feature_names),
        dtypes=list(dtypes),
        hyperparams=merged,
        arrays=arrays,
        party_id=party_id,
        created_at=created_at or _now(),
        preprocessor_sha256=preprocessor_sha256,
    )


# ------------------------------------------------------------------- export
def _export_linear(source: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    coef = np.asarray(source.coef_, dtype=float)
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)
    intercept = np.asarray(source.intercept_, dtype=float).reshape(-1)
    arrays: dict[str, np.ndarray] = {"coef": coef, "intercept": intercept}
    is_classifier = hasattr(source, "classes_")
    meta: dict[str, Any] = {
        "estimator": type(source).__name__,
        "task": "classifier" if is_classifier else "regressor",
    }
    if is_classifier:
        arrays["classes"] = np.asarray(source.classes_)
    return arrays, meta


def _export_tree(source: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    trees: list[Any] = []
    if hasattr(source, "tree_"):
        trees = [source.tree_]
    elif hasattr(source, "estimators_") and len(source.estimators_) > 0:
        extracted = [getattr(est, "tree_", None) for est in source.estimators_]
        if any(tree is None for tree in extracted):
            raise ModelCardError(
                f"{type(source).__name__}.estimators_ contains members without tree_; "
                "only DecisionTree/RandomForest-style trees are exportable in v1"
            )
        trees = extracted
    if not trees:
        raise ModelCardError(f"{type(source).__name__} has no tree_ to export")

    arrays: dict[str, np.ndarray] = {}
    for index, tree in enumerate(trees):
        prefix = f"tree.{index}."
        arrays[prefix + "children_left"] = np.asarray(tree.children_left, dtype=np.int64).copy()
        arrays[prefix + "children_right"] = np.asarray(tree.children_right, dtype=np.int64).copy()
        arrays[prefix + "feature"] = np.asarray(tree.feature, dtype=np.int64).copy()
        arrays[prefix + "threshold"] = np.asarray(tree.threshold, dtype=float).copy()
        arrays[prefix + "impurity"] = np.asarray(tree.impurity, dtype=float).copy()
        arrays[prefix + "n_node_samples"] = np.asarray(
            tree.n_node_samples, dtype=np.int64
        ).copy()
        arrays[prefix + "weighted_n_node_samples"] = np.asarray(
            tree.weighted_n_node_samples, dtype=float
        ).copy()
        arrays[prefix + "value"] = np.asarray(tree.value, dtype=float).copy()

    is_classifier = hasattr(source, "classes_")
    meta: dict[str, Any] = {
        "estimator": type(source).__name__,
        "task": "classifier" if is_classifier else "regressor",
        "n_trees": len(trees),
        "n_outputs": 1,
    }
    if is_classifier:
        arrays["classes"] = np.asarray(source.classes_)
    return arrays, meta


def _describe_torch_architecture(module: Any) -> list[dict[str, Any]]:
    import torch.nn as nn  # noqa: PLC0415 - lazy torch import keeps the package FHE-free

    if not isinstance(module, nn.Sequential):
        raise ModelCardError(
            "torch_state v1 supports torch.nn.Sequential of Linear/ReLU layers only, got "
            f"{type(module).__name__}"
        )
    architecture: list[dict[str, Any]] = []
    for child in module:
        if isinstance(child, nn.Linear):
            architecture.append(
                {
                    "type": "Linear",
                    "in_features": int(child.in_features),
                    "out_features": int(child.out_features),
                    "bias": child.bias is not None,
                }
            )
        elif isinstance(child, nn.ReLU):
            architecture.append({"type": "ReLU"})
        else:
            raise ModelCardError(
                "torch_state v1 supports Linear/ReLU layers only, got "
                f"{type(child).__name__} in the Sequential"
            )
    return architecture


def _export_torch_state(module: Any) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    architecture = _describe_torch_architecture(module)
    arrays: dict[str, np.ndarray] = {}
    for name, tensor in module.state_dict().items():
        if name.endswith("_packed") or not hasattr(tensor, "detach"):
            continue
        array = tensor.detach().cpu().numpy().copy()
        if array.dtype.kind not in "iufb":
            raise ModelCardError(
                f"torch_state array {name!r} has dtype {array.dtype}; only numeric tensors "
                "are exportable"
            )
        arrays[name] = array
    if not arrays:
        raise ModelCardError("torch_state export produced no state-dict tensors")
    return arrays, architecture


# --------------------------------------------------------------------- import
def card_to_estimator(card: ModelCard) -> Any:
    """Rebuild a plain fitted estimator from a validated card.

    Side of the FHE boundary: **coordinator**, plaintext. Linear cards become a scikit-learn
    ``LogisticRegression``/``LinearRegression``; tree cards a fitted ``DecisionTree*`` or
    ``RandomForest*``; ``torch_state`` cards a ``torch.nn.Sequential``.

    Raises:
        ModelCardError: On an invalid card or a family this layer cannot rebuild.
    """
    validate_model_card(card)
    if card.family == "linear":
        return _linear_to_estimator(card)
    if card.family == "tree":
        return _tree_to_estimator(card)
    if card.family == "torch_state":
        return _torch_to_estimator(card)
    raise ModelCardError(f"unsupported family {card.family!r}")  # pragma: no cover


def _linear_to_estimator(card: ModelCard) -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: PLC0415

    coef = np.asarray(card.arrays["coef"], dtype=float)
    intercept = np.asarray(card.arrays["intercept"], dtype=float).reshape(-1)
    task = card.hyperparams["task"]
    if task == "classifier":
        estimator = LogisticRegression()
        estimator.coef_ = coef.copy()
        estimator.intercept_ = intercept.copy()
        estimator.classes_ = np.asarray(card.arrays["classes"]).copy()
        estimator.n_features_in_ = card.n_features
        estimator.n_iter_ = np.zeros(coef.shape[0], dtype=np.int32)
        return estimator
    estimator = LinearRegression()
    estimator.coef_ = coef[0].copy()
    estimator.intercept_ = float(intercept[0])
    estimator.n_features_in_ = card.n_features
    return estimator


def _tree_depth(left: np.ndarray, right: np.ndarray) -> int:
    depth = 0
    frontier = [0]
    while frontier:
        depth += 1
        children: list[int] = []
        for node in frontier:
            if left[node] >= 0:
                children.append(int(left[node]))
                children.append(int(right[node]))
        frontier = children
    return depth - 1


def _rebuild_sklearn_tree(card: ModelCard, index: int) -> Any:
    from sklearn.tree import (  # noqa: PLC0415 - lazy sklearn tree machinery
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        _tree,
    )

    prefix = f"tree.{index}."
    arrays = card.arrays
    left = np.asarray(arrays[prefix + "children_left"], dtype=np.int64)
    right = np.asarray(arrays[prefix + "children_right"], dtype=np.int64)
    nodes = left.shape[0]
    task = card.hyperparams["task"]
    classes = arrays.get("classes")
    n_classes = int(len(classes)) if classes is not None else 1
    tree_obj = _tree.Tree(
        n_features=card.n_features,
        n_classes=np.asarray([n_classes], dtype=np.intp),
        n_outputs=1,
    )
    node_dtype = np.dtype(
        [
            ("left_child", "<i8"),
            ("right_child", "<i8"),
            ("feature", "<i8"),
            ("threshold", "<f8"),
            ("impurity", "<f8"),
            ("n_node_samples", "<i8"),
            ("weighted_n_node_samples", "<f8"),
            ("missing_go_to_left", "u1"),
        ]
    )
    node_array = np.zeros(nodes, dtype=node_dtype)
    node_array["left_child"] = left
    node_array["right_child"] = right
    node_array["feature"] = np.asarray(arrays[prefix + "feature"], dtype=np.int64)
    node_array["threshold"] = np.asarray(arrays[prefix + "threshold"], dtype=float)
    node_array["impurity"] = np.asarray(arrays[prefix + "impurity"], dtype=float)
    node_array["n_node_samples"] = np.asarray(arrays[prefix + "n_node_samples"], dtype=np.int64)
    node_array["weighted_n_node_samples"] = np.asarray(
        arrays[prefix + "weighted_n_node_samples"], dtype=float
    )
    node_array["missing_go_to_left"] = np.where(left != -1, 1, 0).astype("u1")
    values = np.asarray(arrays[prefix + "value"], dtype=float).reshape(nodes, 1, n_classes)
    max_depth = _tree_depth(left, right)
    tree_obj.__setstate__(
        {"max_depth": max_depth, "node_count": nodes, "nodes": node_array, "values": values}
    )

    if task == "classifier":
        estimator: Any = DecisionTreeClassifier(max_depth=max_depth)
        estimator.classes_ = np.asarray(classes).copy()
        estimator.n_classes_ = n_classes
    else:
        estimator = DecisionTreeRegressor(max_depth=max_depth)
        estimator.n_classes_ = None
    estimator.tree_ = tree_obj
    estimator.n_outputs_ = 1
    estimator.n_features_in_ = card.n_features
    estimator.max_features_ = card.n_features
    return estimator


def _tree_to_estimator(card: ModelCard) -> Any:
    n_trees = int(card.hyperparams.get("n_trees", 1))
    trees = [_rebuild_sklearn_tree(card, index) for index in range(n_trees)]
    if n_trees == 1:
        return trees[0]
    from sklearn.ensemble import (  # noqa: PLC0415
        RandomForestClassifier,
        RandomForestRegressor,
    )

    task = card.hyperparams["task"]
    if task == "classifier":
        forest: Any = RandomForestClassifier(n_estimators=n_trees)
        forest.classes_ = np.asarray(card.arrays["classes"]).copy()
        forest.n_classes_ = len(forest.classes_)
    else:
        forest = RandomForestRegressor(n_estimators=n_trees)
        forest.n_classes_ = None
    forest.estimators_ = trees
    forest.n_outputs_ = 1
    forest.n_features_in_ = card.n_features
    forest.n_estimators = n_trees
    return forest


def _torch_to_estimator(card: ModelCard) -> Any:
    import torch  # noqa: PLC0415 - lazy torch import
    import torch.nn as nn  # noqa: PLC0415

    layers: list[Any] = []
    for layer in card.hyperparams["architecture"]:
        if layer["type"] == "Linear":
            layers.append(
                nn.Linear(layer["in_features"], layer["out_features"], bias=layer.get("bias", True))
            )
        elif layer["type"] == "ReLU":
            layers.append(nn.ReLU())
        else:  # pragma: no cover - validation refuses unknown layer types
            raise ModelCardError(f"unsupported torch_state layer {layer['type']!r}")
    module = nn.Sequential(*layers)
    state = {
        name: torch.from_numpy(np.asarray(array).copy())
        for name, array in card.arrays.items()
    }
    try:
        module.load_state_dict(state, strict=True)
    except Exception as error:  # noqa: BLE001 - torch raises several types
        raise ModelCardError(
            f"torch_state arrays do not match the declared architecture: {error}"
        ) from error
    module.eval()
    return module


def card_to_fhe_estimator(card: ModelCard, X: Any, *, n_bits: Any = 4) -> Any:
    """Build a fitted Concrete ML estimator from a linear/tree card with ``from_sklearn_model``.

    Side of the FHE boundary: **coordinator**, plaintext; the returned estimator is quantised
    (fitted) but not compiled. ``concrete`` is imported here, lazily.

    Args:
        card: Validated linear or tree model card.
        X: Representative plaintext inputs for quantisation (the shared preprocessor's output
            space).
        n_bits: Quantisation width passed to Concrete's ``from_sklearn_model`` (an int for
            trees, int or ``{"op_inputs": ..., "op_weights": ...}`` for linear models).

    Returns:
        A fitted ``concrete.ml.sklearn`` estimator ready for ``compile()``.

    Raises:
        ModelCardError: For ``torch_state`` cards (use the neural adapters) or a family that
            has no Concrete wrapper.
    """
    validate_model_card(card)
    if card.family == "torch_state":
        raise ModelCardError(
            "card_to_fhe_estimator supports linear/tree cards only; a torch_state card is a "
            "plain state dict and compiles through hesurrogate.adapters.neural"
        )
    estimator = card_to_estimator(card)
    task = card.hyperparams["task"]
    n_trees = int(card.hyperparams.get("n_trees", 1)) if card.family == "tree" else 1
    from concrete.ml.sklearn import (  # noqa: PLC0415 - lazy FHE backend import
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        LinearRegression,
        LogisticRegression,
        RandomForestClassifier,
        RandomForestRegressor,
    )

    if card.family == "linear":
        wrapper = LogisticRegression if task == "classifier" else LinearRegression
    elif task == "classifier":
        wrapper = RandomForestClassifier if n_trees > 1 else DecisionTreeClassifier
    else:
        wrapper = RandomForestRegressor if n_trees > 1 else DecisionTreeRegressor
    return wrapper.from_sklearn_model(estimator, np.asarray(X), n_bits=n_bits)
