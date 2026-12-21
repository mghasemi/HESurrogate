"""Surrogate search, evolutionary pipeline search, and the FHE pipeline split.

* :mod:`hesurrogate.core.split` — :class:`SplitFHEPipeline`, the client/server
  boundary as executable code (Phase 1.2).
* ``SurrogateRandomCV``, ``EOA``/``AML`` with FHE hyperparameters and bit-width
  constraints land here in Phase 2.

Importing this package pulls scikit-learn but **not** the FHE backend: a terminal
estimator is only instantiated when a pipeline is actually built.
"""

from hesurrogate.core.split import (
    FHEBoundaryError,
    FHEPipelineNotCompiledError,
    SplitFHEPipeline,
)

__all__ = ["SplitFHEPipeline", "FHEBoundaryError", "FHEPipelineNotCompiledError"]
