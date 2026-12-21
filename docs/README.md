# docs

Documentation home for HESurrogate.

- `../README.md` — install, environment, and the FHE design invariants.
- `../AGENTS.md` — the agent/contributor contract (what may cross the FHE boundary,
  how to run tests, where the local reference material lives).
- Per-phase design notes, one per landed phase:
  `phase1-3-design.md` (torch/Brevitas/ONNX adapters), `phase2-design.md` (search + profiling),
  `phase3-design.md` (calibration, compilation, verification gate), `phase4-design.md` (split
  bundles, provenance, architecture gate).
- The implementation plan (`../hesurrogate_implementation_plan.md`) is a
  **local-only, git-ignored** file by the owner's choice; it is the canonical spec
  and is read from disk, not from version control.

Sphinx API documentation lands in Phase 8.3.
