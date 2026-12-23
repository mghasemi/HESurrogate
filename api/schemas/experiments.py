"""Schemas for FHE experiments and compilation (plan §3.1, §4.1).

The FHE knobs are grouped the way a scientist reasons about them: a **search space** (what
may vary), a **budget** (what a deployment will accept), and **effort** (how hard to look).
``evaluation_mode`` defaults to ``simulate`` because that is what the search actually
scores; ``clear`` exists to measure the plaintext baseline, not as an equivalent claim.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FHESearchSpace(BaseModel):
    """Ranges the search may sample for the FHE half of the pipeline."""

    n_bits_min: int = Field(default=2, ge=2, le=8)
    n_bits_max: int = Field(default=6, ge=2, le=8)
    #: ``p_error`` or ``global_p_error`` — never both; Concrete refuses the pair.
    error_mode: str = "p_error"
    p_error: float | None = None
    global_p_error: float | None = None
    #: Accumulator rounding; accepted only for adapter-backed terminals (torch/Brevitas
    #: /ONNX), whose ``compile()`` exposes the parameter on concrete-ml 1.9.
    rounding_threshold_bits: int | list[int] | None = None
    #: ``{"min": 1, "max": 6}`` style bounds for tree-shaped candidates.
    max_depth: dict[str, int] | None = None
    n_estimators: dict[str, int] | None = None


class FHEBudget(BaseModel):
    """Deployment budgets a candidate must respect to be worth compiling."""

    max_bit_width: int | None = Field(default=24, ge=4, le=64)
    max_estimated_latency_ms: float | None = None


class SearchEffort(BaseModel):
    """How much search to spend (the outer surrogate is plaintext; this is CPU time)."""

    cv: int = Field(default=3, ge=2, le=5)
    max_iter: int = Field(default=4, ge=1, le=50)
    min_evals: int = Field(default=2, ge=1, le=50)


class ExperimentRequest(BaseModel):
    """A complete experiment request."""

    estimator: str = "LogisticRegression"
    #: How the candidate(s) are searched: ``surrogate`` (FHESurrogateSearch over the FHE
    #: space), ``eoa`` (FHEAML evolutionary structure search, plaintext screen + FHE rescore
    #: of the winner), or ``single`` (one fixed pipeline at ``n_bits_max``, no search).
    strategy: Literal["surrogate", "eoa", "single"] = "surrogate"
    #: EOA generations (``strategy='eoa'`` only).
    max_generations: int = Field(default=3, ge=1, le=50)
    #: Iterations of the surrogate search: candidate evaluations for ``surrogate`` and
    #: AML ``max_evals`` for ``eoa``. ``None`` keeps ``search.max_iter``.
    surrogate_itrs: int | None = Field(default=None, ge=1, le=50)
    fhe_search_space: FHESearchSpace = Field(default_factory=FHESearchSpace)
    fhe_budget: FHEBudget = Field(default_factory=FHEBudget)
    search: SearchEffort = Field(default_factory=SearchEffort)
    evaluation_mode: str = "simulate"
    partition: str = "train"
    calibration_partition: str = "calibration"
    #: Plaintext client-side preprocessing chain (``StandardScaler``/``MinMaxScaler``/
    #: ``passthrough``). Categorical encoders are not wired into the search yet.
    client_steps: list[str] = Field(default_factory=lambda: ["StandardScaler"])
    model_params: dict[str, Any] = Field(default_factory=dict)
    random_state: int = 0
    label: str | None = None


class BaselineRequest(BaseModel):
    """A quick single-pipeline baseline bundle (no search), compiled in one job."""

    estimator: str = "LogisticRegression"
    client_steps: list[str] = Field(default_factory=lambda: ["StandardScaler"])
    model_params: dict[str, Any] = Field(default_factory=dict)
    partition: str = "train"
    calibration_partition: str = "calibration"
    #: Fixed ``n_bits`` for the single candidate; both range bounds are set to it.
    n_bits: int = Field(default=4, ge=2, le=8)
    error_mode: str = "p_error"
    p_error: float | None = None
    global_p_error: float | None = None
    rounding_threshold_bits: int | list[int] | None = None
    random_state: int = 0
    n_verify_samples: int = Field(default=3, ge=1, le=20)
    rust_export: bool = False
    verify_execute: bool = False
    #: Optional explicit version; omitted means ``baseline-<estimator>-b<n_bits>-<stamp>``.
    version: str | None = None
    label: str | None = None


class CompileRequest(BaseModel):
    """Everything the calibration → compile → verify stage needs."""

    estimator: str = "LogisticRegression"
    fhe_search_space: FHESearchSpace = Field(default_factory=FHESearchSpace)
    model_params: dict[str, Any] = Field(default_factory=dict)
    client_steps: list[str] = Field(default_factory=lambda: ["StandardScaler"])
    partition: str = "train"
    calibration_partition: str = "calibration"
    evaluation_mode: str = "simulate"
    random_state: int = 0
    n_verify_samples: int = Field(default=3, ge=1, le=20)
    ciphertext_format: str = "concrete"
    #: ``FHEModelDev.save()`` already defaults to ``via_mlir=True``; the flag is accepted
    #: and recorded so a client ported from SKSurrogate keeps working.
    via_mlir: bool = True
    #: Emit the ``concrete-macro`` Rust crate scaffold next to ``server.zip``.
    rust_export: bool = False
    #: Run the encrypted release gate (keygen + ``fhe="execute"``, two repeats). Expensive
    #: and nondeterministic across keygens, so it is opt-in per compilation.
    verify_execute: bool = False
    #: Register the compiled bundle in ``HEModelRegistry`` as a ``candidate`` version.
    #: Named ``register_bundle`` because ``register`` shadows ``BaseModel.register``.
    register_bundle: bool = True
    #: Federation hand-off (plan F2.3): compile this aggregation draft instead of building
    #: a pipeline from ``estimator``/``fhe_search_space``. The federation block is carried
    #: into the manifest as ``configuration.federation``.
    federation_aggregation: str | None = None
    label: str | None = None
