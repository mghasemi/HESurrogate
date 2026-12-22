"""Domain routers of the HESurrogate control plane.

One module per workflow domain, each owning its own prefix and its own authorization
dependency. ``api.main`` only wires them together:

============================  ==========================================
module                        prefix
============================  ==========================================
:mod:`~api.routers.health`    ``/api`` (health, readiness, policy)
:mod:`~api.routers.auth`      ``/api/auth``
:mod:`~api.routers.jobs`      ``/api/jobs``
:mod:`~api.routers.legacy`    the Phase-6 dashboard routes (``/``, ``/api/experiments``)
============================  ==========================================

Datasets, design, experiments, compilation, bundles, evaluation, explainability, gates,
registry, keys and inference land on top of these in later phases of the API plan.
"""
