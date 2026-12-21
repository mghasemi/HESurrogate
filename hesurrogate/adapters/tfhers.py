"""TFHE-rs ciphertext interoperability — the structural gate and the measured stack block.

Plan §2 Phase 7.2 asks for ``ciphertext_format="tfhe-rs"`` compilation so that a model's
inputs and outputs are TFHE-rs radix ciphertexts that an external Rust program can consume.
Concrete ML 1.9.0 does expose the flag (``DecisionTreeClassifier`` / ``RandomForestClassifier``
/ ``XGBClassifier`` at ``n_bits=8``), and ``concrete.fhe.tfhers`` exists in
``concrete-python`` 2.10.0 — but the **execution** half of that path is measurably broken on
this pin:

* ``predict(fhe="simulate")`` raises ``ValueError: Simulation with TFHE-rs ciphertext
  inputs/outputs is not yet implemented`` — so nothing Phase 2–5 built (surrogate scoring,
  explainability, fidelity) can be computed for such a circuit;
* ``predict(fhe="execute")`` runs and returns **wrong labels** (measured 3 of 5 disagreeing
  with the plaintext model on a separable toy set);
* ``tfhers.bridge.import_value(<radix ciphertext>)`` aborts the interpreter (panic
  ``the size limit has been reached`` from concrete-cpu's C API), and
  ``FHEModelClient.get_serialized_evaluation_keys(include_tfhers_key=True)`` sometimes
  aborts too (``malloc(): corrupted top size``).

The root cause is a parameter disagreement, not a bug in the caller: the compiled circuit's
input LWE dimension is 2048 (poly 1024), while ``concrete_ml_extensions.get_crypto_params_radix()``
— the only source of TFHE-rs parameters available to the Python layer — describes a
834-dimension / poly-2048 / ``pbs_base_log=23`` keyset. A ciphertext produced with the latter
cannot fit the buffer the former allocates. Concrete's own manual scopes this feature to
**Concrete v2.11+**, which is newer than the pin this project is required to keep.

This module therefore ships the *structure* (which estimators can carry the format, what the
format costs) and refuses the *execution* claim, with the version boundary expressed as data
so an upgrade lifts the refusal instead of requiring a code change.
"""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, version
from typing import Any

__all__ = [
    "TFHERS_REQUIRED_N_BITS",
    "TFHERS_SUPPORTED_ESTIMATORS",
    "TFHERSError",
    "tfhe_rs_status",
    "require_tfhe_rs_support",
    "normalise_ciphertext_format",
]

#: ``n_bits`` the concrete-ml implementation requires. Anything else is refused by
#: concrete-ml with a bare ``AssertionError``; we name it before the compile starts.
TFHERS_REQUIRED_N_BITS = 8

#: The only terminal estimators concrete-ml 1.9.0 accepts for the radix format.
TFHERS_SUPPORTED_ESTIMATORS = (
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "XGBClassifier",
)

#: First concrete-python release whose manual claims TFHE-rs ciphertext interoperability.
TFHERS_MIN_CONCRETE_VERSION = "2.11"

#: Formats this pipeline accepts at all.
_CIPHERTEXT_FORMATS = ("concrete", "tfhe-rs")


class TFHERSError(ValueError):
    """Raised when a TFHE-rs ciphertext request cannot be honoured on this stack."""


def _concrete_python_version() -> str | None:
    try:
        return version("concrete-python")
    except PackageNotFoundError:  # pragma: no cover - environment dependent
        return None


def _version_tuple(text: str) -> tuple[int, ...]:
    """Leading numeric parts of a version string (``2.11.0`` -> ``(2, 11, 0)``)."""
    parts = re.findall(r"\d+", text)
    return tuple(int(part) for part in parts[:3])


def normalise_ciphertext_format(value: Any) -> str:
    """Coerce a ``CiphertextFormat`` enum (or string) to its wire value.

    ``concrete.ml.common.utils.CiphertextFormat`` is a ``str`` enum, so ``str(member)``
    renders ``"CiphertextFormat.TFHE_RS"`` while ``member.value`` renders ``"tfhe-rs"``.
    Comparing the rendered form (as concrete-ml's own ``is_valid`` does) would work for
    equality but would put an unusable string in a manifest, so normalise explicitly.
    """
    if value is None:
        return "concrete"
    raw = getattr(value, "value", value)
    text = str(raw).strip().lower()
    if text not in _CIPHERTEXT_FORMATS:
        raise TFHERSError(
            f"unknown ciphertext_format {value!r}: expected one of {list(_CIPHERTEXT_FORMATS)}"
        )
    return text


def _unwrap_n_bits(value: Any) -> Any:
    """The scalar bit width behind concrete-ml's ``n_bits`` forms.

    Tree estimators expand an ``n_bits=8`` request into ``{"op_inputs": 8, "op_leaves": 8}``,
    and quantisers store either an int or a dict; the radix format cares about the *input*
    width, so unwrap to it rather than comparing the container.
    """
    if isinstance(value, dict):
        for key in ("op_inputs", "n_bits"):
            if key in value:
                return _unwrap_n_bits(value[key])
        return None
    return value


def _effective_input_bits(estimator: Any) -> Any:
    """The bit width the compiled circuit actually quantises inputs at."""
    quantizers = getattr(estimator, "input_quantizers", None)
    if quantizers:
        width = _unwrap_n_bits(getattr(quantizers[0], "n_bits", None))
        if width is not None:
            return width
    return _unwrap_n_bits(getattr(estimator, "n_bits", None))


def tfhe_rs_status(estimator: Any) -> dict[str, Any]:
    """Whether *estimator* can carry TFHE-rs ciphertexts, and why not.

    This is a **structural** answer (class name + bit width) plus the pinned-stack verdict.
    It never compiles, never keygens and never imports a radix ciphertext: every one of those
    steps is either expensive or, on this pin, able to abort the interpreter.

    Args:
        estimator: The terminal FHE estimator of a fitted :class:`SplitFHEPipeline`.

    Returns:
        A JSON-safe dict with ``structurally_supported``, ``stack_blocked``, the
        ``concrete_python`` version it was judged against, and a human-readable ``reason``.
    """
    name = type(estimator).__name__
    n_bits = _effective_input_bits(estimator)
    structural_problems: list[str] = []
    if name not in TFHERS_SUPPORTED_ESTIMATORS:
        structural_problems.append(
            f"{name} is not one of the estimators concrete-ml 1.9.0 accepts for the radix "
            f"format ({', '.join(TFHERS_SUPPORTED_ESTIMATORS)})"
        )
    if n_bits != TFHERS_REQUIRED_N_BITS:
        structural_problems.append(
            f"n_bits={n_bits!r} but the radix format requires n_bits={TFHERS_REQUIRED_N_BITS}"
        )

    concrete_version = _concrete_python_version()
    stack_blocked = True
    if concrete_version is not None and _version_tuple(concrete_version) >= _version_tuple(
        TFHERS_MIN_CONCRETE_VERSION
    ):  # pragma: no cover - unreachable on the pinned 2.10.0 stack
        stack_blocked = False

    if structural_problems:
        reason = "; ".join(structural_problems)
    elif stack_blocked:
        reason = (
            f"concrete-python {concrete_version} carries the tfhe-rs types but not the "
            "execution half: importing a radix ciphertext panics in concrete-cpu "
            "('the size limit has been reached') because the compiled circuit's input LWE "
            "dimension and the radix keyset parameters disagree, predict(fhe='execute') "
            "returns wrong labels, and simulate() is unimplemented. Concrete's manual scopes "
            f"this feature to v{TFHERS_MIN_CONCRETE_VERSION}+."
        )
    else:
        reason = "structurally supported and the installed concrete-python is new enough."

    return {
        "estimator": name,
        "n_bits": n_bits,
        "requires_n_bits": TFHERS_REQUIRED_N_BITS,
        "structurally_supported": not structural_problems,
        "stack_blocked": stack_blocked,
        "concrete_python": concrete_version,
        "min_concrete_version": TFHERS_MIN_CONCRETE_VERSION,
        "reason": reason,
        "simulate_supported": False,
        "structural_problems": structural_problems,
    }


def require_tfhe_rs_support(estimator: Any, *, allow_unmeasured: bool = False) -> dict[str, Any]:
    """Validate a TFHE-rs request before Concrete gets a chance to fail obscurely.

    Args:
        estimator: The terminal FHE estimator.
        allow_unmeasured: Compile anyway when only the *stack* is the blocker. This is the
            escape hatch for probing a newer concrete-python; it never permits a structurally
            invalid request, and the resulting circuit still cannot be bundled or served.

    Returns:
        The :func:`tfhe_rs_status` record, so the caller can attach it to telemetry.

    Raises:
        TFHERSError: On a structural violation, or on a stack that cannot execute the format
            (unless ``allow_unmeasured`` is set).
    """
    status = tfhe_rs_status(estimator)
    if not status["structurally_supported"]:
        raise TFHERSError(
            "TFHE-rs ciphertext inputs/outputs are unavailable for this estimator: "
            + status["reason"]
            + ". Compile with ciphertext_format='concrete' (the default) instead."
        )
    if status["stack_blocked"] and not allow_unmeasured:
        raise TFHERSError(
            "refusing ciphertext_format='tfhe-rs': " + status["reason"] + " Pass "
            "allow_unmeasured_tfhe_rs=True only to probe a stack you have measured yourself; "
            "such a circuit cannot be bundled, served, simulated or scored."
        )
    return status
