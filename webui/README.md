# webui

Single-file dashboard for the control plane (implementation plan §2 Phase 6.3). No node
toolchain, no bundler: `index.html` is served by `api.main:create_control_plane` at `/`.

What it shows:

- **experiment form** — `n_bits` range, max accumulator bit width, optional latency
  budget and `p_error`, CV folds, search budget, and the simulation toggle. The demo
  dataset is two 4-feature Gaussian blobs generated in the browser with a fixed seed.
- **leaderboard** — one row per `POST /api/experiments`: simulated accuracy, float
  accuracy, float-vs-simulated agreement, max integer bit width, PBS count, and the
  **mode** every accuracy came from.
- **registry** — task/version, estimator, target `os/arch` badge, circuit counters,
  `client.zip` SHA-256 (truncated, full value in the manifest), and a link to the
  client-specs archive served by the mounted FHE runtime at `/runtime`.
- **refused by design** — the §6.4 exclusions and where they live instead.

Run it with:

```bash
HESURROGATE_REGISTRY_ROOT=build/registry \
  uvicorn --factory api.main:create_control_plane --port 8000
```

The UI performs no inference itself. Encrypted calls go to the runtime mount
(`/runtime/api/models/.../predict-fhe`), which accepts ciphertexts only.
