"""HESurrogate — FHE-aware surrogate-assisted AutoML.

A Concrete / Concrete ML analogue of SKSurrogate. The library keeps SKSurrogate's
optimization core (``SurrogateRandomCV``, ``EOA``/``AML`` search, reproducible
bundles, post-hoc diagnostics) and re-targets it at models that can be compiled to
Fully Homomorphic Encryption circuits.

Package layout (implementation plan §2 Phase 0.1)::

    hesurrogate/core/       surrogate search, EOA/AML, SplitFHEPipeline
    hesurrogate/adapters/   Concrete ML, PyTorch/Brevitas, ONNX wrappers
    hesurrogate/compiler/   inputset calibration, compilation, circuit profiler
    hesurrogate/bundle/     HEModelBundle, ExperimentManifest, HEModelRegistry
    hesurrogate/explain/    simulation-backed explainability, ALE, SALib, conformal
    hesurrogate/runtime/    client crypto SDK + server FHE runtime

Two invariants that every module must respect:

1. **Plaintext search, simulated evaluation.** Optimisation and cross-validation
   run in plaintext; candidate scoring uses Concrete ML's simulation mode
   (``fhe="simulate"``) so quantisation and PBS noise are visible without paying
   encrypted-execution latency.
2. **Strict client/server split.** A pipeline is ``client_preprocessor``
   (``pipeline[:-1]``, arbitrary scikit-learn) followed by ``fhe_estimator``
   (``pipeline[-1]``, compilable by Concrete ML). Nothing else may cross the FHE
   boundary.

Importing this package does not import ``concrete`` or ``concrete.ml``: the FHE
backend is loaded lazily so that tooling (docs builds, manifest readers, the
registry) works on machines without a compiled-concrete wheel.
"""

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
