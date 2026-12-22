"""Experiment-design endpoints: stateless wrappers over ``SKSurrogate.design``.

Design of experiments runs entirely in plaintext — it proposes *where to look* (bit-width,
tree depth, ensemble size, learning rate), and it never evaluates the objective. The
router therefore imports no FHE backend and holds no state.

Bounded continuous numeric domains only; the library rejects anything else. Both the
SKSurrogate-compatible names (``/latin-hypercube``, ``/suggest-next``) and the API plan's
aliases (``/initial-plan``, ``/suggest``) are exposed, so a ported client does not have to
be rewritten to use this service.
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field
from SKSurrogate.design import latin_hypercube, suggest_next_point

from ..deps import bad_request, finite_or_none

router = APIRouter(prefix="/api/design", tags=["experiment-design"])


class Variable(BaseModel):
    """One bounded continuous design variable."""

    name: str = Field(min_length=1, max_length=100)
    low: float
    high: float


def _bounds(variables):
    names = [variable.name for variable in variables]
    if len(set(names)) != len(names):
        raise bad_request("Variable names must be unique")
    return names, [[variable.low, variable.high] for variable in variables]


class LatinHypercubeRequest(BaseModel):
    """Request a space-filling initial design."""

    variables: list[Variable] = Field(min_length=1, max_length=100)
    n_samples: int = Field(default=10, ge=1, le=10000)
    random_state: int | None = 0


class SuggestNextRequest(BaseModel):
    """Request one next point from a fitted GP-LCB acquisition."""

    variables: list[Variable] = Field(min_length=1, max_length=100)
    samples: list[list[float]] = Field(min_length=2)
    values: list[float] = Field(min_length=2)
    n_candidates: int = Field(default=1000, ge=1, le=10000)
    beta: float = Field(default=2.0, gt=0.0)
    random_state: int | None = 0


def _latin_hypercube(body: LatinHypercubeRequest):
    names, bounds = _bounds(body.variables)
    try:
        design = latin_hypercube(bounds, body.n_samples, random_state=body.random_state)
    except ValueError as exc:
        raise bad_request(str(exc)) from exc
    return {
        "columns": names,
        "points": [[finite_or_none(value) for value in row] for row in design.tolist()],
    }


def _suggest_next(body: SuggestNextRequest):
    names, bounds = _bounds(body.variables)
    try:
        result = suggest_next_point(
            body.samples,
            body.values,
            bounds,
            n_candidates=body.n_candidates,
            beta=body.beta,
            random_state=body.random_state,
        )
    except ValueError as exc:
        raise bad_request(str(exc)) from exc
    return {"columns": names, "result": _jsonable(result)}


@router.post("/latin-hypercube")
def latin_hypercube_endpoint(body: LatinHypercubeRequest):
    """A Latin-hypercube initial design over bounded numeric variables."""
    return _latin_hypercube(body)


@router.post("/initial-plan")
def initial_plan(body: LatinHypercubeRequest):
    """Alias of :func:`latin_hypercube_endpoint` (API plan §2.3)."""
    return _latin_hypercube(body)


@router.post("/suggest-next")
def suggest_next(body: SuggestNextRequest):
    """Recommend the next point, minimizing the observed scalar objective."""
    return _suggest_next(body)


@router.post("/suggest")
def suggest(body: SuggestNextRequest):
    """Alias of :func:`suggest_next` (API plan §2.3)."""
    return _suggest_next(body)


def _jsonable(value):
    """Convert numpy scalars/arrays in the library's result dict to plain JSON values."""
    import numpy as np

    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return finite_or_none(value)
    if isinstance(value, np.integer):
        return int(value)
    return value
