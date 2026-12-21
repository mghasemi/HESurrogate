"""FHE hyperparameter search space (implementation plan §2 Phase 2.1).

Adds the cryptographic/quantisation knobs to SKSurrogate's search language and keeps
the translation to Concrete's ``compile()`` arguments in one place.

Why the parameters are flat
---------------------------
``SurrogateRandomCV`` samples a vector of scalars and calls
``estimator.set_params(**parameters)``; a nested dict like
``rounding_threshold_bits={"n_bits": 6, "method": "approximate"}`` cannot be a domain.
So the search samples **flat** knobs (`fhe_rounding_bits`, `fhe_error_mode`, …) and
:func:`compile_kwargs` rebuilds the nested dictionary at compile time. That also keeps
``get_params``/``clone`` working, which the search depends on.

Two constraint classes, deliberately separated
----------------------------------------------
* **Structural** — derivable from the parameter vector without fitting anything
  (:func:`forbidden_rules`). Encoded as SKSurrogate ``forbidden`` callables, so a
  rejected candidate costs nothing. Example: ``p_error`` and ``global_p_error`` are
  mutually exclusive in Concrete, and a tree ensemble's comparison count
  (``max_depth x n_estimators``) is the cost driver the search should respect.
* **Numeric** — only knowable after a real ``compile()`` (max integer bit-width,
  compile failure, latency). Those are enforced by the scorer in
  ``hesurrogate.core.objective`` and recorded per trial (Phase 2.3), never here.

Ranges are *policies*, not physics
----------------------------------
``n_bits`` 2–8 and the error-rate window are defaults chosen for tabular FHE work; they
are constructor arguments, not constants. Where a number is Concrete's own limit it is
noted. Nothing here claims a measured performance property.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from SKSurrogate.structsearch import Categorical, Integer, Real

__all__ = [
    "FHEParameterSpace",
    "DEFAULT_SPACE",
    "fhe_domains",
    "forbidden_rules",
    "compile_kwargs",
    "n_bits_for",
    "FHE_PARAM_PREFIX",
]

#: Every knob this module owns is prefixed, so it can never collide with an
#: estimator's own parameter (``n_bits`` lives on the Concrete ML estimator, and the
#: wrapper forwards to it under ``<step>__n_bits``).
FHE_PARAM_PREFIX = "fhe_"

#: Relative slack on the closed range checks. SKSurrogate's samplers can return a value
#: a few ULPs outside an endpoint (``Real(1e-4, 1e-1)`` was observed to yield
#: ``0.10000000000000002``); rejecting that as "not from this space" threw away
#: legitimate candidates mid-search.
_RANGE_RELATIVE_SLACK = 1e-9


@dataclass(frozen=True)
class FHEParameterSpace:
    """Ranges for the FHE half of a search space.

    Args:
        n_bits: Inclusive range for quantisation bit-width. Concrete supports wider
            integers, but 2–8 is where tabular models stay within accumulator budget
            without rounding; widen deliberately, not by default.
        rounding_bits: Candidate values for ``rounding_threshold_bits`` (``None``
            disables accumulator rounding). **Defaults to ``(None,)`` because the knob
            does not exist for the sklearn catalogue**: ``concrete.ml.sklearn``
            estimators' ``compile()`` has no ``rounding_threshold_bits`` parameter on
            concrete-ml 1.9 — only the torch/Brevitas/ONNX compile helpers do (Phase
            1.3). Widen this to e.g. ``(None, 4, 5, 6)`` only for adapter-backed
            pipelines, or the search spends every such candidate on a rejection.
        rounding_method: Concrete's rounding method; ``"approximate"`` is faster and
            less exact, ``"exact"`` preserves bit-equality at a latency cost.
        error_modes: Which PBS-error knob may be sampled — Concrete rejects supplying
            both ``p_error`` and ``global_p_error`` at once.
        error_rate: Inclusive log-scaled range for the sampled error probability.
        max_depth: Range for tree depth, when the pipeline exposes it.
        n_estimators: Range for ensemble size, when the pipeline exposes it.
        comparison_budget: Optional cap on ``max_depth * n_estimators`` — the product
            that drives comparison circuits. ``None`` disables the rule.

    Note:
        ``global_p_error`` is not honoured in simulation (Concrete sets it to 0 there),
        so a search scored by ``fhe="simulate"`` cannot actually measure it. Keep the
        knob for exchangeability with encrypted runs, and say so in the audit export.
    """

    n_bits: tuple[int, int] = (2, 8)
    rounding_bits: tuple[int | None, ...] = (None,)
    rounding_method: str = "approximate"
    error_modes: tuple[str, ...] = ("p_error", "global_p_error")
    error_rate: tuple[float, float] = (1e-4, 1e-1)
    max_depth: tuple[int, int] = (1, 6)
    n_estimators: tuple[int, int] = (1, 16)
    comparison_budget: int | None = 256
    depth_key: str = "max_depth"
    estimators_key: str = "n_estimators"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def for_adapters(cls, **overrides: Any) -> FHEParameterSpace:
        """Space for adapter-backed terminals (torch / Brevitas-QAT / ONNX).

        Those are the only estimators whose ``compile()`` accepts
        ``rounding_threshold_bits``, so sampling non-``None`` rounding widths here is a
        real knob rather than a guaranteed rejection. Measured on concrete-ml 1.9: the
        ``concrete.ml.sklearn`` ``compile()`` has no such parameter, the
        ``concrete.ml.torch.compile_*`` helpers do (``SplitFHEPipeline.
        supports_rounding_threshold_bits()`` answers this per estimator).

        Verified admissible values on this stack: ``{"n_bits": 4, "method":
        "approximate"}`` on a Brevitas QAT MLP compiles in 0.16 s with the same 7-bit
        circuit as without rounding.
        """
        settings: dict[str, Any] = {"rounding_bits": (None, 4, 6)}
        settings.update(overrides)
        return cls(**settings)


DEFAULT_SPACE = FHEParameterSpace()


def fhe_domains(space: FHEParameterSpace = DEFAULT_SPACE) -> dict[str, Any]:
    """Return SKSurrogate domain objects for the FHE knobs.

    The result plugs straight into ``SurrogateRandomCV(params=...)`` /
    ``param_distributions=``; every value is an ``Integer``/``Real``/``Categorical``
    from ``SKSurrogate.structsearch``, exactly what its validator expects.
    """
    low, high = space.n_bits
    if low < 2:
        raise ValueError(f"n_bits lower bound must be >= 2, got {low}")
    rate_low, rate_high = space.error_rate
    if not 0.0 < rate_low <= rate_high < 1.0:
        raise ValueError(f"error_rate must satisfy 0 < low <= high < 1, got {space.error_rate}")
    if not space.error_modes:
        raise ValueError("error_modes must name at least one of 'p_error'/'global_p_error'")
    invalid = set(space.error_modes) - {"p_error", "global_p_error"}
    if invalid:
        raise ValueError(f"unknown error modes: {sorted(invalid)}")

    return {
        f"{FHE_PARAM_PREFIX}n_bits": Integer(low, high),
        f"{FHE_PARAM_PREFIX}rounding_bits": Categorical(list(space.rounding_bits)),
        f"{FHE_PARAM_PREFIX}error_mode": Categorical(list(space.error_modes)),
        f"{FHE_PARAM_PREFIX}error_rate": Real(rate_low, rate_high, scale="log"),
    }


def forbidden_rules(
    space: FHEParameterSpace = DEFAULT_SPACE,
    *,
    extra: Iterable[Callable[[dict[str, Any]], bool]] = (),
) -> list[Callable[[dict[str, Any]], bool]]:
    """Structural FHE rules for ``SurrogateRandomCV(forbidden=...)``.

    Each rule takes the candidate's parameter dict and returns ``True`` when the
    combination must be rejected. Rules are cheap: they run before any fit.
    """
    rules: list[Callable[[dict[str, Any]], bool]] = []

    def both_error_knobs(parameters: dict[str, Any]) -> bool:
        """Concrete refuses to receive both p_error and global_p_error."""
        return (
            parameters.get(f"{FHE_PARAM_PREFIX}error_mode") is None
            and parameters.get("p_error") is not None
            and parameters.get("global_p_error") is not None
        )

    both_error_knobs.__name__ = "p_error_conflicts_with_global_p_error"
    rules.append(both_error_knobs)

    if space.comparison_budget is not None:
        budget = int(space.comparison_budget)

        def comparison_budget_exceeded(parameters: dict[str, Any]) -> bool:
            """Tree cost is depth x n_estimators comparisons; cap the product."""
            depth = parameters.get(space.depth_key)
            estimators = parameters.get(space.estimators_key)
            if depth is None or estimators is None:
                return False
            try:
                return float(depth) * float(estimators) > budget
            except (TypeError, ValueError):
                return False

        comparison_budget_exceeded.__name__ = f"comparisons_exceed_{budget}"
        rules.append(comparison_budget_exceeded)

    rules.extend(extra)
    return rules


def compile_kwargs(
    parameters: dict[str, Any],
    space: FHEParameterSpace = DEFAULT_SPACE,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Translate flat FHE search parameters into ``compile()`` keyword arguments.

    Args:
        parameters: A candidate's parameter dict (flat names, as sampled).
        space: The space the candidate came from (for bounds checking).
        strict: Raise on out-of-range values and on unknown ``fhe_*`` names instead of
            dropping them silently. Keep ``True`` in the search path: a knob that
            never reaches ``compile()`` is a knob the search only *thinks* it tuned.

    Returns:
        Keyword arguments for :meth:`SplitFHEPipeline.compile` — never both
        ``p_error`` and ``global_p_error``, and ``rounding_threshold_bits`` only when
        the sampled ``fhe_rounding_bits`` is not ``None``.
    """
    kwargs: dict[str, Any] = {}
    unknown = [
        key
        for key in parameters
        if key.startswith(FHE_PARAM_PREFIX)
        and key
        not in {
            f"{FHE_PARAM_PREFIX}n_bits",
            f"{FHE_PARAM_PREFIX}rounding_bits",
            f"{FHE_PARAM_PREFIX}error_mode",
            f"{FHE_PARAM_PREFIX}error_rate",
        }
    ]
    if unknown and strict:
        raise ValueError(
            f"unknown FHE search parameter(s) {sorted(unknown)}: they would never reach "
            "compile(), so the search would report a tuned knob that does nothing. "
            "Known knobs are n_bits, rounding_bits, error_mode, error_rate."
        )

    mode = parameters.get(f"{FHE_PARAM_PREFIX}error_mode")
    rate = parameters.get(f"{FHE_PARAM_PREFIX}error_rate")
    if mode is not None:
        if mode not in {"p_error", "global_p_error"}:
            raise ValueError(f"fhe_error_mode must be 'p_error' or 'global_p_error', got {mode!r}")
        if rate is None:
            raise ValueError(
                f"fhe_error_mode={mode!r} needs fhe_error_rate; supplying a mode without a "
                "rate would silently leave Concrete's default in place."
            )
        rate = float(rate)
        low, high = space.error_rate
        # A float sampled at a closed boundary lands an epsilon outside it
        # (``Real(1e-4, 1e-1)`` produced 0.10000000000000002 in a real search). Treating
        # that as "not from this space" silently discarded a legitimate candidate, so the
        # range check carries a relative slack and the value is clipped into the closed
        # interval before it reaches Concrete.
        slack = _RANGE_RELATIVE_SLACK
        if strict and not (
            low - abs(low) * slack <= rate <= high + abs(high) * slack
        ):
            raise ValueError(
                f"fhe_error_rate={rate!r} is outside the space's range [{low}, {high}]. "
                "A rate outside the sampled range means the candidate did not come from "
                "this space."
            )
        kwargs[mode] = min(max(rate, low), high)
    elif rate is not None and strict:
        raise ValueError("fhe_error_rate was sampled without fhe_error_mode; cannot pick a knob.")

    # Explicit knobs win over the sampled mode — and the conflict is an error, never a
    # silent preference for one of them (Concrete rejects the pair outright).
    if parameters.get("p_error") is not None and parameters.get("global_p_error") is not None:
        raise ValueError(
            "both p_error and global_p_error were supplied; Concrete accepts exactly one "
            "(they parameterise the same error budget at different granularity)."
        )
    for knob in ("p_error", "global_p_error"):
        if parameters.get(knob) is not None:
            if knob in kwargs:
                raise ValueError(f"{knob} supplied twice (as a flat FHE knob and directly).")
            kwargs[knob] = float(parameters[knob])

    rounding = parameters.get(f"{FHE_PARAM_PREFIX}rounding_bits")
    if rounding is not None:
        kwargs["rounding_threshold_bits"] = {
            "n_bits": int(rounding),
            "method": space.rounding_method,
        }

    return kwargs


def n_bits_for(parameters: dict[str, Any], space: FHEParameterSpace = DEFAULT_SPACE) -> int | None:
    """The sampled ``n_bits`` value, bounds-checked, or ``None`` when absent."""
    value = parameters.get(f"{FHE_PARAM_PREFIX}n_bits")
    if value is None:
        return None
    bits = int(round(float(value)))
    low, high = space.n_bits
    if not low <= bits <= high:
        raise ValueError(f"fhe_n_bits={bits} is outside the space's range [{low}, {high}]")
    return bits
