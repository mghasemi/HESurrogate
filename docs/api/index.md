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
   hesurrogate.adapters.tfhers
```

## Cryptographic backends

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.backends.base
   hesurrogate.backends.policy
   hesurrogate.backends.concrete_ml
   hesurrogate.backends.openfhe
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
   hesurrogate.bundle.rust_export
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

## Serving runtime (Phase 6)

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.runtime.protocol
   hesurrogate.runtime.client
   hesurrogate.runtime.client.client
   hesurrogate.runtime.client.guardrails
   hesurrogate.runtime.client.key_storage
   hesurrogate.runtime.server.server
   hesurrogate.runtime.server.app
   hesurrogate.runtime.server.policy
   hesurrogate.serve_fhe
```

## Control plane (Phase 6)

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.control.experiments
   hesurrogate.control.fidelity
   hesurrogate.control.worker
```

## Hybrid structure (P6.2b)

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.adapters.hybrid
   hesurrogate.bundle.hybrid_bundle
   hesurrogate.runtime.client.hybrid
   hesurrogate.runtime.server.hybrid
   hesurrogate.compiler.hybrid_stage
```

## Federation (plan F1–F6)

```{eval-rst}
.. autosummary::
   :toctree: _generated
   :nosignatures:

   hesurrogate.federation.model_card
   hesurrogate.federation.adapters
   hesurrogate.federation.aggregate
   hesurrogate.federation.encrypted
   hesurrogate.federation.dp
   hesurrogate.federation.cli
```

`api/federation.py` and `api/routers/federation.py` (host app, imported via `api.main`) expose
the import routes (F1), aggregation drafts and DP provenance (F2/F3). The operator/client
walkthrough is documented in {doc}`../guides/multi-client`; the design record and measured
tables are {doc}`../federation-design`. The Web UI Federation page is covered in
{doc}`../webui-design`.

`api/` (FastAPI control plane), `webui/` (React/Vite SPA; legacy single-file dashboard in
`webui/legacy/index.html`) and `hesurrogate_mcp/`
(MCP server) are **host applications**, not importable library modules: they need the
`[api]` / `[mcp]` extras and are documented in {doc}`../guides/serving` / {doc}`../webui-design` rather
than generated from docstrings. The multi-dataset cohort EDA layer lives in `api/cohort.py`
and `api/linkage.py` and is documented in {doc}`../guides/cohort-eda` and the cohort section
of {doc}`../api-design`.
