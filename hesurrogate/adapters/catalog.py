"""The Concrete ML estimator catalogue and the FHE-compilability contract.

Two jobs live here:

1. **The allow-list.** Which estimators may appear as the ``fhe_estimator`` (the
   terminal, server-side step) of a :class:`~hesurrogate.core.split.SplitFHEPipeline`.
   The list is explicit rather than derived from ``dir(concrete.ml.sklearn)`` so
   that (a) typing helpers such as ``Dict``/``List``/``Union`` can never leak in,
   and (b) each entry can carry provenance metadata the search space needs.
2. **The contract.** :func:`check_fhe_estimator` is the single place that decides
   whether an object is allowed to cross the FHE boundary. It is structural
   (duck-typed), not nominally typed, so Phase 1.3's Brevitas/ONNX adapters can
   satisfy it by implementing the same five members.

Nothing here imports ``concrete`` at module scope. The catalogue is built on first
use, so ``import hesurrogate`` stays free of the FHE backend (enforced in CI).

Measurement discipline
----------------------
The ``fhe_notes`` strings state only what was *observed* on concrete-ml 1.9.0 /
concrete-python 2.10.0 by reading the traced op-graph
(``circuit.graph.format()``) and the compiled circuit's reported bit-width:

* linear/GLM models trace to an affine graph (``q_X``, ``matmul``, ``sum``,
  ``multiply``, ``subtract``, ``add``) with **no comparison op** — a Poisson
  regression traces *identically* to a plain linear model, i.e. its link
  function is a post-processor, not an in-circuit PBS;
* tree/ensemble models trace comparison ops (``greater_equal``, ``less``,
  ``equal``) plus ``truncate_bit_pattern``, one comparison per node per tree;
* **no TLU/PBS node appears in the traced graph at all** — PBS insertion happens
  during compilation, so a PBS count is *not* derivable from ``graph.format()``.
  Do not claim PBS counts from this layer.

``KNeighborsClassifier`` is deliberately *not* in the allow-list: it raises
``RuntimeError: NoParametersFound`` at ``n_bits`` 4 and 6 and
"function cannot be compiled" at 8 (measured on a 5-feature toy problem), so it
cannot currently produce a deployable circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "EstimatorInfo",
    "FHE_COMPILABLE_MEMBERS",
    "EXCLUDED_FAMILIES",
    "EXCLUDED_ESTIMATORS",
    "UnsupportedEstimatorError",
    "check_fhe_estimator",
    "is_fhe_estimator",
    "get_catalog",
    "get_fhe_estimator",
    "list_fhe_estimators",
    "catalog_table",
]

#: Members a terminal estimator must expose to be usable inside an FHE circuit.
#: ``compile`` lowers the quantised op-graph; ``predict`` must accept ``fhe=``;
#: ``is_compiled``/``fhe_circuit`` expose circuit state.
FHE_COMPILABLE_MEMBERS = ("fit", "compile", "predict", "is_compiled", "fhe_circuit")

#: Estimator families that cannot be compiled, keyed by family. Each reason is
#: user-facing: it is what the error message will say.
EXCLUDED_FAMILIES: dict[str, str] = {
    "lightgbm": "LightGBM's leaf-wise growth has no Concrete ML lowering.",
    "rgf": "Regularized Greedy Forest has no Concrete ML converter.",
    "svc": "RBF/kernel SVMs need transcendental kernel evaluations that are out of FHE budget.",
    "nvsvc": "Same kernel-SVM limitation as SVC.",
    "svr": "Same kernel-SVM limitation as SVC.",
    "nusvr": "Same kernel-SVM limitation as SVC.",
    "gaussian_process": (
        "Gaussian-process predictors require repeated kernel inversions, "
        "which are not expressible in FHE."
    ),
    "imbalanced-learn": (
        "In-circuit resampling would need to inspect labels inside the circuit; "
        "resampling must happen client-side."
    ),
}

#: Individual estimators that exist in ``concrete.ml.sklearn`` but cannot produce a
#: deployable circuit on this stack. Measured, not inherited from a doc page —
#: ``tests/core/test_split_pipeline.py`` documents the failing call.
EXCLUDED_ESTIMATORS: dict[str, str] = {
    "KNeighborsClassifier": (
        "compile() fails on concrete-ml 1.9.0: RuntimeError: NoParametersFound at "
        "n_bits=4 and 6, and 'function cannot be compiled' at n_bits=8 (5-feature toy "
        "problem, n_neighbors=3). The encrypted distance computation has no admissible "
        "cryptographic parameters, so it cannot be deployed. Re-evaluate after an "
        "upstream concrete-python upgrade before admitting it."
    ),
    "HybridFHEModel": (
        "a hybrid model splits one network into several FHE segments and executes each one "
        "through a remote server (concrete-ml 1.9: compile_model + per-module clients + a "
        "server address; no terminal compile()/fhe_circuit). The client/server contract "
        "allows exactly one server-side step, so hybrid execution is a Phase 6 runtime "
        "concern, not a terminal estimator. Use a single-module adapter "
        "(hesurrogate.adapters.neural) for each FHE segment."
    ),
}


class UnsupportedEstimatorError(TypeError):
    """Raised when an object may not act as the terminal (server-side) FHE step."""


@dataclass(frozen=True)
class EstimatorInfo:
    """Provenance for one catalogue entry.

    Attributes:
        name: Public identifier used in search spaces and manifests.
        family: Grouping used by the default grids (linear/glm/tree/ensemble/neural).
        tasks: ML tasks the estimator supports (``classification``/``regression``).
        class_path: Fully-qualified import path, recorded in manifests so a bundle
            can be validated against the installing environment.
        fhe_notes: Observed structure of the compiled circuit and its deployment
            cost drivers. Qualitative on purpose — no per-model timings that would
            go stale.
    """

    name: str
    family: str
    tasks: tuple[str, ...]
    class_path: str
    fhe_notes: str = ""
    #: Valid construction defaults. Every entry needs one, so that
    #: ``get_fhe_estimator(name)`` never produces an object that cannot compile.
    defaults: dict[str, Any] = field(default_factory=lambda: {"n_bits": 4})
    #: Where this estimator keeps its bit-width knobs. Linear/tree models take a
    #: single ``n_bits``; quantised neural networks **reject** ``n_bits`` and take
    #: ``module__n_w_bits`` / ``module__n_a_bits`` / ``module__n_accum_bits``
    #: instead (concrete-ml 1.9 raises ValueError otherwise). Phase 2.1 samples
    #: exactly these names.
    bit_width_params: tuple[str, ...] = ("n_bits",)

    def make(self, **params: Any) -> Any:
        """Instantiate the estimator, merging catalogue defaults with ``params``."""
        import importlib

        module_name, _, attr = self.class_path.rpartition(".")
        resolved = {**self.defaults, **params}
        return getattr(importlib.import_module(module_name), attr)(**resolved)

    def bit_widths(self, **overrides: Any) -> dict[str, Any]:
        """Current bit-width settings, as a manifest-friendly dict."""
        resolved = {**self.defaults, **overrides}
        return {name: resolved.get(name) for name in self.bit_width_params}


_AFFINE = (
    "Traced graph is purely affine (q_X/matmul/sum/multiply/subtract/add): no comparison ops."
)
_TREE = "One comparison op per node per tree, plus truncate_bit_pattern; depth drives bit-width."
_ENSEMBLE = (
    "Comparison ops scale with n_estimators x depth; the product is what must fit the bit budget."
)

#: Curated allow-list. Every entry was verified importable *and compile-able* in
#: concrete-ml 1.9.0; ``tests/core/test_split_pipeline.py`` asserts the catalogue
#: matches the module and that the exclusion lists are neither stale nor fictional.
_CATALOG_SPEC: tuple[EstimatorInfo, ...] = (
    # --- linear models ---
    EstimatorInfo("LogisticRegression", "linear", ("classification",),
                  "concrete.ml.sklearn.LogisticRegression",
                  _AFFINE + " The sigmoid is a post-processor, not an in-circuit PBS."),
    EstimatorInfo("LinearRegression", "linear", ("regression",),
                  "concrete.ml.sklearn.LinearRegression", _AFFINE),
    EstimatorInfo("Ridge", "linear", ("regression",), "concrete.ml.sklearn.Ridge", _AFFINE),
    EstimatorInfo("Lasso", "linear", ("regression",), "concrete.ml.sklearn.Lasso", _AFFINE),
    EstimatorInfo("ElasticNet", "linear", ("regression",), "concrete.ml.sklearn.ElasticNet",
                  _AFFINE),
    EstimatorInfo("SGDClassifier", "linear", ("classification",),
                  "concrete.ml.sklearn.SGDClassifier", _AFFINE),
    EstimatorInfo("SGDRegressor", "linear", ("regression",), "concrete.ml.sklearn.SGDRegressor",
                  _AFFINE),
    EstimatorInfo("LinearSVC", "linear", ("classification",),
                  "concrete.ml.sklearn.LinearSVC",
                  _AFFINE + " Training is plaintext hinge loss; inference is a dot product."),
    EstimatorInfo("LinearSVR", "linear", ("regression",), "concrete.ml.sklearn.LinearSVR", _AFFINE),
    # --- generalised linear models ---
    EstimatorInfo("PoissonRegressor", "glm", ("regression",),
                  "concrete.ml.sklearn.PoissonRegressor",
                  _AFFINE + " Verified: traces identically to a linear model; the exponential "
                  "link is a post-processor. Requires non-negative targets."),
    EstimatorInfo("TweedieRegressor", "glm", ("regression",),
                  "concrete.ml.sklearn.TweedieRegressor", _AFFINE),
    EstimatorInfo("GammaRegressor", "glm", ("regression",),
                  "concrete.ml.sklearn.GammaRegressor", _AFFINE),
    # --- trees and tree ensembles ---
    EstimatorInfo("DecisionTreeClassifier", "tree", ("classification",),
                  "concrete.ml.sklearn.DecisionTreeClassifier", _TREE),
    EstimatorInfo("DecisionTreeRegressor", "tree", ("regression",),
                  "concrete.ml.sklearn.DecisionTreeRegressor", _TREE),
    EstimatorInfo("RandomForestClassifier", "ensemble", ("classification",),
                  "concrete.ml.sklearn.RandomForestClassifier", _ENSEMBLE),
    EstimatorInfo("RandomForestRegressor", "ensemble", ("regression",),
                  "concrete.ml.sklearn.RandomForestRegressor", _ENSEMBLE),
    EstimatorInfo("XGBClassifier", "ensemble", ("classification",),
                  "concrete.ml.sklearn.XGBClassifier",
                  _ENSEMBLE + " Converted from the fitted booster, so train in plaintext first."),
    EstimatorInfo("XGBRegressor", "ensemble", ("regression",),
                  "concrete.ml.sklearn.XGBRegressor", _ENSEMBLE),
    # --- built-in neural networks (Skorch + Brevitas QAT) ---
    EstimatorInfo("NeuralNetClassifier", "neural", ("classification",),
                  "concrete.ml.sklearn.NeuralNetClassifier",
                  "QAT network. Structure depends entirely on the module; accumulator "
                  "rounding (rounding_threshold_bits) is usually required once depth > 2. "
                  "Rejects `n_bits` — bit-width lives on the module (see bit_width_params).",
                  defaults={"module__n_w_bits": 3, "module__n_a_bits": 3,
                            "module__n_accum_bits": 16, "max_epochs": 5},
                  bit_width_params=("module__n_w_bits", "module__n_a_bits",
                                    "module__n_accum_bits")),
    EstimatorInfo("NeuralNetRegressor", "neural", ("regression",),
                  "concrete.ml.sklearn.NeuralNetRegressor",
                  "Same caveat as NeuralNetClassifier: measure the compiled bits per model.",
                  defaults={"module__n_w_bits": 3, "module__n_a_bits": 3,
                            "module__n_accum_bits": 16, "max_epochs": 5},
                  bit_width_params=("module__n_w_bits", "module__n_a_bits",
                                    "module__n_accum_bits")),
)

_catalog_cache: dict[str, EstimatorInfo] | None = None


def get_catalog() -> dict[str, EstimatorInfo]:
    """Return the allow-list (built lazily, cached)."""
    global _catalog_cache
    if _catalog_cache is None:
        _catalog_cache = {info.name: info for info in _CATALOG_SPEC}
    return _catalog_cache


def list_fhe_estimators(*, family: str | None = None, task: str | None = None) -> list[str]:
    """Names in the catalogue, optionally filtered by family and/or task."""
    out = []
    for name, info in get_catalog().items():
        if family is not None and info.family != family:
            continue
        if task is not None and task not in info.tasks:
            continue
        out.append(name)
    return out


def get_fhe_estimator(name: str, **params: Any) -> Any:
    """Instantiate a catalogue estimator by name."""
    catalog = get_catalog()
    if name not in catalog:
        excluded = ""
        if name in EXCLUDED_ESTIMATORS:
            excluded = f" {name} is excluded: {EXCLUDED_ESTIMATORS[name]}"
        raise KeyError(
            f"{name!r} is not in the FHE estimator catalogue. "
            f"Available: {', '.join(sorted(catalog))}. "
            f"Deliberately excluded families: {', '.join(sorted(EXCLUDED_FAMILIES))}.{excluded}"
        )
    return catalog[name].make(**params)


@runtime_checkable
class CompilableEstimator(Protocol):
    """Structural contract for an object allowed to cross the FHE boundary.

    Declared for documentation and for ``isinstance`` checks by third-party code;
    :func:`is_fhe_estimator` uses ``hasattr`` internally because runtime-checkable
    protocols with properties are fragile across Python versions.
    """

    def fit(self, X: Any, y: Any) -> Any:
        """Fit in plaintext on data the **client** already transformed."""
        ...

    def compile(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        """Lower the quantised graph to a circuit on a plaintext calibration inputset."""
        ...

    def predict(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        """Predict with an explicit ``fhe=`` mode: disable / simulate / execute."""
        ...

    @property
    def is_compiled(self) -> bool:
        """Whether a circuit exists for the fitted model."""
        ...

    @property
    def fhe_circuit(self) -> Any:
        """The compiled circuit, or ``None`` before ``compile``."""
        ...


def is_fhe_estimator(obj: Any) -> bool:
    """True when ``obj`` structurally satisfies the FHE-compilability contract."""
    return all(hasattr(obj, member) for member in FHE_COMPILABLE_MEMBERS)


def check_fhe_estimator(obj: Any, *, role: str = "fhe_estimator") -> None:
    """Raise :class:`UnsupportedEstimatorError` unless ``obj`` may cross the boundary.

    The message is written for the person who will hit it: it names the object,
    the missing members, and — when the class is a known exclusion — why that
    family can never work.
    """
    if isinstance(obj, type):
        raise UnsupportedEstimatorError(
            f"{role} must be an instance, got the class {obj.__name__!r}. "
            "Instantiate it (e.g. LogisticRegression(n_bits=4))."
        )

    missing = [m for m in FHE_COMPILABLE_MEMBERS if not hasattr(obj, m)]
    if not missing:
        return

    cls = type(obj).__name__
    lines = [
        f"{cls!r} cannot be the {role}: it does not implement the Concrete ML FHE "
        f"contract (missing {', '.join(missing)}).",
        f"  {role} must be fitted, compile()-able and able to predict with fhe=. "
        f"Use hesurrogate.adapters.catalog.list_fhe_estimators(), or wrap the model in "
        f"an adapter exposing {', '.join(FHE_COMPILABLE_MEMBERS)}.",
    ]
    hint = exclusion_hint(cls)
    if hint:
        lines.append(f"  {hint}")
    raise UnsupportedEstimatorError("\n".join(lines))


def exclusion_hint(cls_name: str) -> str:
    """Explanation for a rejection, keyed on the estimator class name."""
    if cls_name in EXCLUDED_ESTIMATORS:
        return f"Excluded estimator: {EXCLUDED_ESTIMATORS[cls_name]}"
    lowered = cls_name.lower()
    for family, reason in EXCLUDED_FAMILIES.items():
        needle = family.replace("_", "").replace("imbalanced-learn", "resampl")
        if needle and needle in lowered:
            return f"Excluded family ({family}): {reason}"
    return ""


def catalog_table() -> str:
    """Markdown table of the catalogue — used by the docs build and tests."""
    lines = [
        "| Estimator | Family | Task | Observed FHE structure |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for info in get_catalog().values():
        lines.append(
            f"| `{info.name}` | {info.family} | {'/'.join(info.tasks)} | "
            f"{info.fhe_notes or '—'} |"
        )
    return "\n".join(lines)
