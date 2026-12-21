# webui

Placeholder for the HESurrogate control-plane UI (implementation plan §2 Phase 6.3).

Planned scope, on top of the SKSurrogate web UI:

- experiment controls for `n_bits`, `p_error` / `global_p_error`, latency budget and
  the simulation toggle;
- leaderboards showing clear-vs-simulated accuracy delta and max circuit bit-width;
- bundle/registry views with per-artifact SHA-256 checksums, target architecture
  badges (`linux/amd64` vs `linux/arm64`) and client-SDK download links.

The frontend is intentionally not scaffolded yet: Phase 6 depends on Phase 4's
`HEModelBundle` layout being final.
