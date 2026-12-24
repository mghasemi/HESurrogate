# Vikunja tracking

The implementation plan (`../hesurrogate_implementation_plan.md`, git-ignored) is tracked in Vikunja
as one parent task per phase and one subtask per numbered plan item.

| Field | Value |
| :--- | :--- |
| Server | `http://192.168.1.70:3456` |
| Project | **HESurrogate — FHE-compatible SKSurrogate** |
| Project id | **42** |
| Tasks | 44 (9 phase parents + 34 subtasks + 1 review task 1126) |

## Task ids

Ids are **global**: `tasks_get`/`tasks_update` take the id below, never the per-project `#index`.
Cross-check `project_id == 42` before any write — ids collide across projects.

| Plan item | Global task id |
| :--- | ---: |
| `P0` | 1014 |
| `P0.1` | 1015 |
| `P0.2` | 1016 |
| `P0.3` | 1017 |
| `P0.4` | 1053 |
| `P1` | 1018 |
| `P1.1` | 1019 |
| `P1.2` | 1020 |
| `P1.3` | 1021 |
| `P2` | 1022 |
| `P2.1` | 1023 |
| `P2.2` | 1024 |
| `P2.3` | 1025 |
| `P2.4` | 1026 |
| `P2.5` | 1027 |
| `P3` | 1028 |
| `P3.1` | 1029 |
| `P3.2` | 1030 |
| `P3.3` | 1031 |
| `P4` | 1032 |
| `P4.1` | 1033 |
| `P4.2` | 1034 |
| `P4.3` | 1035 |
| `P4.4` | 1036 |
| `P5` | 1037 |
| `P5.1` | 1038 |
| `P5.2` | 1039 |
| `P5.3` | 1040 |
| `P6` | 1041 |
| `P6.1` | 1042 |
| `P6.2` | 1043 |
| `P6.3` | 1044 |
| `P6.4` | 1045 |
| `P6.2b` | 1054 |
| `P6.2b.1` | 1055 |
| `P6.2b.2` | 1056 |
| `P7` | 1046 |
| `P7.1` | 1047 |
| `P7.2` | 1048 |
| `P8` | 1049 |
| `P8.1` | 1050 |
| `P8.2` | 1051 |
| `P8.3` | 1052 |

| Extra task | Global task id |
| :--- | ---: |
| Review 2026-12-22 (doc/tracker inconsistencies) | 1126 |

## Status snapshot (2026-12-22)

| Item | State |
| :--- | :--- |
| P0.1, P0.2 (amd64), P0.3 | done |
| P0.4 (linux/arm64) | **open — blocked upstream** (no aarch64 wheel; Zama image amd64-only) |
| P0 | open — only P0.4 remains, upstream-blocked |
| P1.1, P1.2, P1.3, P1 | done (catalogue, split pipeline, torch/Brevitas/ONNX adapters) |
| P2.1–P2.5, P2 | done (search space, simulation scoring, penalties, profiler/objective, search + AML/audit) |
| P3.1–P3.3, P3 | done (calibration coverage, compilation + artifacts, three-way verification gate) |
| P4.1–P4.4, P4 | done (.hebundle layout, manifest provenance, fail-closed verify/load, architecture gate) |
| P5.1–P5.3, P5 | done (simulation-bound diagnostics, float-vs-FHE fidelity, report bundle) |
| P6.1–P6.4 | done (client SDK, FHE runtime, control plane + dashboard + MCP, exclusions) |
| P6.2b.1 (hybrid adapter, bundle, simulate gate) | done |
| P6.2b.2 (hybrid runtime, key lifecycle, encrypted gate) | done |
| P6 | done (incl. P6.2b hybrid runtime) |
| P7.1 (MLIR summary, Rust crate scaffold, manifest digests) | done |
| P7.2 (TFHE-rs radix format) | **open — blocked upstream** (concrete-python 2.10.0 cannot import/execute a radix ciphertext; Concrete scopes the feature to v2.11+) |
| P7 | open — 1 of 2 subtasks done |
| P8.1 (three executed example notebooks) | done |
| P8.2 (benchmark suite across linear/tree/XGBoost/QAT) | done |
| P8.3 (deployment + migration guides) | done, published on Read the Docs (<https://hesurrogate.readthedocs.io/en/latest/>) |
| P8 | done (P8.1–P8.3 closed 2026-12-21; docs hosted on Read the Docs 2026-12-23) |
| Review task 1126 | done (2026-12-22) — catalogue count 20 + pin test, P8 status, test-count snapshot |

Documentation is now a gate, not a release chore: `docs/` is a Sphinx + MyST site
(`docs/conf.py`, `.readthedocs.yaml`, `requirements-docs.txt`) with per-module autosummary
API pages generated from the docstrings. Phase 8 closed the remaining content — the executed
notebook suite (`docs/notebooks.md`), the deployment guide and the SKSurrogate migration guide
— and the built site is hosted on Read the Docs at <https://hesurrogate.readthedocs.io/en/latest/>
(project `hesurrogate`, connected to `mghasemi/HESurrogate`; GitHub webhook integration
`338496` / repo hook `729110761` triggers builds on pushes to `main`). The 2026-12-22 coverage audit added `docs/phase0-design.md`
and `docs/phase8-design.md`, expanded `phase1-3-design.md` to P1.1/P1.2/P1.3, refreshed
`README.md` and `docs/index.md`, completed the API/Web UI pages and the deployment route
inventory (commit `4ed9415`); `sphinx -W` builds clean.

Project 42 totals: 44 tasks, 40 done, 4 open — the two upstream-blocked children (1053, 1048)
and their parents (1014, 1046).

Test state (2026-12-23): `pytest -m "not fhe_compile and not fhe_execute"` → 506 tests;
the full suite collects 523 (17 Tier-2 `fhe_compile`/`fhe_execute` tests) on this host.
Web UI Vitest: 86 tests in 14 files (`npm run test` in `webui/`).
That count includes the API and Web UI phases, which landed after the earlier 270-test
snapshot. Phase 6 added 41 tests (protocol framing, client schema + encrypted roundtrip,
runtime gates and HTTP, control plane, MCP tools, and the main-thread-compilation pin);
P6.2b added 32 (hybrid adapter, bundle + leak guards, client loading, simulate gate,
runtime routes + key policy, and the two-keygen encrypted roundtrip); Phase 7 added 26 plus
a `fhe_compile` subprocess gate that pins the TFHE-rs abort; Phase 8 added 2 (QAT
reproducibility, and a guard that two different seeds still differ), plus three notebooks
whose acceptance gate is headless execution rather than pytest.

## Conventions

- A phase parent closes only when **all** of its subtasks are done, in one update that carries the
  evidence (commits, verification numbers, closed subtask ids).
- Remaining/gated work keeps its task open with the named entry condition; never create tasks for
  scope invented while reviewing, and never delete a dead branch — close it with the reason.
- Descriptions are pointers plus acceptance criteria, not copies of the plan body: the repo file
  stays canonical.

## The API plan (`hesurrogate_api_implementation_plan.md`)

The control-plane/serving API is a **second** plan and a **second** Vikunja project. It is
described in `docs/api-design.md`; its measured snapshot is `benchmarks/api_flow.json`.

| Field | Value |
| :--- | :--- |
| Project | **HESurrogate API — Control Plane & Serving (P0–P8)** |
| Project id | **43** |
| Tasks | 34 (9 phase parents + 25 subtasks) |
| State | all delivered and closed (2026-12-21); review correction notes appended 2026-12-22 on 1083 (five HTTP-backed MCP tools) and 1086 (`EXPOSE 8013`) |

| Plan item | Global task id |
| :--- | ---: |
| `P0` | 1057 |
| `P0.1` | 1058 |
| `P0.2` | 1059 |
| `P0.3` | 1060 |
| `P1` | 1061 |
| `P1.1` | 1062 |
| `P1.2` | 1063 |
| `P2` | 1064 |
| `P2.1` | 1065 |
| `P2.2` | 1066 |
| `P2.3` | 1067 |
| `P3` | 1068 |
| `P3.1` | 1069 |
| `P3.2` | 1070 |
| `P4` | 1071 |
| `P4.1` | 1072 |
| `P4.2` | 1073 |
| `P5` | 1074 |
| `P5.1` | 1075 |
| `P5.2` | 1076 |
| `P5.3` | 1077 |
| `P6` | 1078 |
| `P6.1` | 1079 |
| `P6.2` | 1080 |
| `P6.3` | 1081 |
| `P6.4` | 1082 |
| `P7` | 1083 |
| `P7.1` | 1084 |
| `P7.2` | 1085 |
| `P7.3` | 1086 |
| `P8` | 1087 |
| `P8.1` | 1088 |
| `P8.2` | 1089 |
| `P8.3` | 1090 |

Same rule as above: ids are global, so check `project_id == 43` before writing, and never use
the per-project `#index`.

## The Web UI plan (`hesurrogate_web_ui_implementation_plan.md`)

The React/Vite control-plane frontend is a **third** plan and a **third** Vikunja
project. The plan file lives outside the repo (`~/Downloads/`); the legacy Phase-6
single-file dashboard now lives at `webui/legacy/index.html` (replaced by the SPA in
`webui/src/`, documented in `docs/webui-design.md`).

| Field | Value |
| :--- | :--- |
| Project | **HESurrogate Web UI — React/Vite Control-Plane Frontend (P0–P8)** |
| Project id | **44** |
| Tasks | 35 (9 phase parents + 26 subtasks) |
| State | all 35 tasks done — P0.1–P8.3 delivered (2026-12-22); phase parent P8 closed (children 1123/1124/1125) |

| Plan item | Global task id |
| :--- | ---: |
| `P0` | 1091 |
| `P0.1` | 1092 |
| `P0.2` | 1093 |
| `P0.3` | 1094 |
| `P1` | 1095 |
| `P1.1` | 1096 |
| `P1.2` | 1097 |
| `P1.3` | 1098 |
| `P1.4` | 1099 |
| `P2` | 1100 |
| `P2.1` | 1101 |
| `P2.2` | 1102 |
| `P2.3` | 1103 |
| `P3` | 1104 |
| `P3.1` | 1105 |
| `P3.2` | 1106 |
| `P3.3` | 1107 |
| `P4` | 1108 |
| `P4.1` | 1109 |
| `P4.2` | 1110 |
| `P5` | 1111 |
| `P5.1` | 1112 |
| `P5.2` | 1113 |
| `P6` | 1114 |
| `P6.1` | 1115 |
| `P6.2` | 1116 |
| `P7` | 1117 |
| `P7.1` | 1118 |
| `P7.2` | 1119 |
| `P7.3` | 1120 |
| `P7.4` | 1121 |
| `P8` | 1122 |
| `P8.1` | 1123 |
| `P8.2` | 1124 |
| `P8.3` | 1125 |

Same rule as above: ids are global, so check `project_id == 44` before writing, and never use
the per-project `#index`.

## The Federation plan (`hesurrogate_federation_implementation_plan.md`)

The federation / multi-client ecosystem plan is a **fourth** plan and a **fourth** Vikunja
project. The plan file is repo-root and git-ignored like the first two; it is canonical and the
task descriptions point at its phase/item numbers. Baseline audit (plan §0): key generation
(`HEModelClient.generate_keys`, `POST /api/keys/...`), encrypted serving
(`POST /api/inference/.../predict-fhe`), SDK access and per-row encryption already exist and are
pinned/maintained; **model import for aggregation, aggregation, DP at aggregation, the client
CLI / dataset-payload helper, and the federation docs are new**.

| Field | Value |
| :--- | :--- |
| Project | **HESurrogate Federation — Multi-Client Models, Keys & DP** |
| Project id | **45** |
| Tasks | 33 (7 phase parents + 26 subtasks) |
| State | complete — 33 done (F0–F6 + 26 subtasks closed 2026-12-23), 0 open |

| Plan item | Global task id |
| :--- | ---: |
| `F0` | 1127 |
| `F0.1` | 1128 |
| `F0.2` | 1129 |
| `F0.3` | 1130 |
| `F1` | 1131 |
| `F1.1` | 1132 |
| `F1.2` | 1133 |
| `F1.3` | 1134 |
| `F1.4` | 1135 |
| `F2` | 1136 |
| `F2.1` | 1137 |
| `F2.2` | 1138 |
| `F2.3` | 1139 |
| `F3` | 1140 |
| `F3.1` | 1141 |
| `F3.2` | 1142 |
| `F3.3` | 1143 |
| `F4` | 1144 |
| `F4.1` | 1145 |
| `F4.2` | 1146 |
| `F4.3` | 1147 |
| `F5` | 1148 |
| `F5.1` | 1149 |
| `F5.2` | 1150 |
| `F5.3` | 1151 |
| `F5.4` | 1152 |
| `F6` | 1153 |
| `F6.1` | 1154 |
| `F6.2` | 1155 |
| `F6.3` | 1156 |
| `F6.4` | 1157 |
| `F6.5` | 1158 |
| `F6.6` | 1159 |

Same rule as above: ids are global, so check `project_id == 45` before writing, and never use
the per-project `#index`.
