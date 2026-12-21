# API reference

Every page below is generated with `autodoc` from the module docstrings, so it always
matches the code. Public functions and classes state **which side of the FHE boundary**
they run on and which `fhe=` mode a value came from; if a docstring stops saying so, that
is a bug in the docstring.

Nothing here is imported from `concrete` or `torch` at module import time: the FHE backend
is loaded inside the functions that need it, so this reference renders on a machine without
a compiled-concrete wheel.

## Core

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.core.split
   hesurrogate.core.evaluation
   hesurrogate.core.search_space
   hesurrogate.core.objective
   hesurrogate.core.search
```

## Adapters

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.adapters.catalog
   hesurrogate.adapters.neural
```

## Compiler

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.compiler.stage
```

## Bundles and registry

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.bundle.he_bundle
   hesurrogate.bundle.registry
   hesurrogate.bundle.mlflow_adapter
```

## Explainability and uncertainty (Phase 5)

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.explain.predictor
   hesurrogate.explain.importance
   hesurrogate.explain.ale
   hesurrogate.explain.sensitivity
   hesurrogate.explain.conformal
   hesurrogate.explain.nested
   hesurrogate.explain.fidelity
   hesurrogate.explain.report
```

## Reserved packages

`hesurrogate.runtime` (Phase 6) currently holds only its package docstring; it appears
here once it has public API.
