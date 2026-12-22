# The control plane and serving API

**What this stage is for.** HESurrogate's library can search, compile and verify FHE models;
SKSurrogate has an API that exposes its optimisation core. This stage is that API, re-targeted
at the FHE stack: a plaintext control plane (datasets, experiments, compilation, bundles,
evaluation, explainability, gates, registry, projects) next to a **zero-trust serving plane**
that exchanges only ciphertexts and public evaluation keys.

Two properties are non-negotiable and shape every route below:

1. the serving process never receives, parses or logs a feature row;
2. every number says which of the three claims it is — `clear` (concrete-ml's quantised graph
   with FHE disabled), `simulate` (the compiled circuit replayed in the Virtual Library) or
   `execute` (keygen + real ciphertext evaluation).

## Layers

| Layer | Code | May import | Runs |
| :--- | :--- | :--- | :--- |
| Core library | `hesurrogate/` | numpy/pandas/concrete/torch (lazily) | anywhere |
| Control plane | `api/` | `hesurrogate`, FastAPI, `requirements-api.txt` | server side, plaintext search |
| Serving plane | `hesurrogate.runtime.server`, `hesurrogate.serve_fhe` | the library only | ciphertexts only |
| Clients | `hesurrogate.runtime.client`, `hesurrogate_mcp/`, `webui/` | HTTP | client side |

`import hesurrogate` still pulls neither `concrete` nor `torch`; `api/` is a host
application, installed by `pip install ".[api]"`, not part of the wheel.

## Decisions

**Port the infrastructure, write the FHE layer.** `config`, `safety`, `auth`, `acl`, `audit`,
`jobs`, `compute`, `logs`, `uploads`, `isolation`, `ratelimit`, `eda`, `preprocessing`,
`preflight`, `reports` came from the reference implementation with the `SKSURROGATE_` prefix
renamed and the storage layout rebased. Everything FHE-specific (search translation,
compilation, bundles, gates, keys, inference) is new, because the library surface differs at
every point that matters.

**A job is the unit of compile-bearing work.** concrete-python's tracer is main-thread-local,
so a search, a compilation or any diagnostic that needs a compiled circuit runs in a spawned
child (`isolation="process"` or `hesurrogate.control.worker.run_in_subprocess`). A FastAPI
handler that compiled in its threadpool would raise
`AttributeError: '_thread._local' object has no attribute 'stack'` — measured, not theorised.

**One error envelope.** `{detail, status, error, request_id}` for every deliberate failure;
`X-Request-ID` is echoed (and honoured when supplied) on every response, including 401s
produced by the auth middleware.

**Diagnostics recompile, and say so.** A compiled circuit cannot be pickled, so a bundle
loaded from disk has the fitted quantised model and no circuit. `load_compiled_bundle`
recompiles it on the calibration partition the manifest recorded and returns
`circuit_provenance.recompiled: true` with the reason. Approximately-rounded circuits are not
reproducible across compiles, so claiming to describe the shipped machine code would be a lie.

**Evaluation keys are bound, not just stored.** `keys/<user>/<task>/<version>/<uid>.ek` plus a
JSON binding of (user, task, resolved version, arch, bytes, sha256, timestamps). A key for
another version is a 409; another user's key is a 403; a key_uid plus an inline key is a 409.
Caps: `HESURROGATE_MAX_EVAL_KEY_MB` (512), `HESURROGATE_MAX_KEYS_PER_TASK` (8), and a TTL
swept on every touch (`HESURROGATE_KEY_TTL_HOURS`, 24).

**Refuse what this pin cannot execute.** `ciphertext_format="tfhe-rs"` is rejected with 422
*before* a job exists: on concrete-python 2.10 the radix format compiles but predicts wrong
labels and its bridge panics (Phase 7 measured this). `rounding_threshold_bits` is rejected
for `concrete.ml.sklearn` terminals, whose `compile()` has no such parameter.

**Hybrid is mounted, not re-implemented.** concrete drives its own hybrid protocol at the app
root (`/list_shapes`, `/get_client`, `/add_key`, `/compute`), so each `.hybridbundle` is
mounted at `/api/hybrid/<model_name>`, keeping the client contract intact.

**Rejected on purpose.** Server-side live drift monitoring, live row explanations, automated
retraining, authenticated /predict over plaintext, heterogeneous stacking ensembles, recursive
encrypted forecasting, and private-key custody. `/api/policy` publishes the list as data, so a
client cannot invent a route and assume it exists.

**Research records are append-only.** A project holds a question, a hypothesis and a decision
criterion, and moves through `proposed → under_investigation → supported | contradicted |
inconclusive`. An illegal transition is a 409 that names the allowed ones, and evidence is only
ever appended — an entry carries the artifacts it cites (version, manifest digest, gate verdict)
so a reader can re-run the check instead of trusting the prose. The rationale is the one behind
`*_before_fix.json` snapshots: a hypothesis edited to fit its result is not evidence.

**Agent access goes through MCP.** `hesurrogate_mcp/server.py` exposes four local
development-time tools (`hesurrogate_search`, `hesurrogate_fidelity`,
`hesurrogate_compile_status`, `hesurrogate_policy`) and five HTTP-backed tools that drive a
running control plane through `_api_request`: `hesurrogate_preflight`,
`hesurrogate_launch_experiment`, `hesurrogate_experiment_result`,
`hesurrogate_gate_verdict` and `hesurrogate_bundle_manifest`. None of them performs encrypted
execution or accepts plaintext feature rows.

## How a client uses it

The chain a real client follows, and the one the end-to-end test executes
(`tests/api/test_e2e_workflow.py`). Server-side steps are HTTP; keygen and decryption happen on
the client and are never sent.

```python
import io, zipfile, pathlib, requests
import numpy as np
from hesurrogate.runtime.client import HEModelClient

API = "http://127.0.0.1:8013"
TASK, VERSION = "credit-g", "production"

# 1. client specs by lifecycle alias (never server.zip)
specs = requests.get(f"{API}/api/models/{TASK}/{VERSION}/client-specs").content
directory = pathlib.Path("/tmp/specs")
zipfile.ZipFile(io.BytesIO(specs)).extractall(directory)

# 2. keygen locally; upload only the public half
client = HEModelClient(directory)
client.generate_keys()
key_uid = requests.post(
    f"{API}/api/keys/{TASK}/{VERSION}",
    data=client.evaluation_keys(),
    headers={"Content-Type": "application/octet-stream"},
).json()["key_uid"]

# 3. a transport: ciphertexts out, ciphertexts back
def send(request):
    return requests.post(
        f"{API}/api/inference/{TASK}/{VERSION}/predict-fhe",
        files=[("payloads", (f"row-{i}.bin", payload, "application/octet-stream"))
               for i, payload in enumerate(request.payloads)],
        headers={"X-Key-UID": key_uid},
    ).content

# 4. labels for a classifier (values for a regressor)
rows = np.array([[0.1, -1.2, 3.4, 0.0]])
labels = client.predict(rows, send)

# 4b. …or the raw circuit outputs, if you want the scores behind them
request = client.prepare_request(rows)
scores = client.decrypt(send(request), n_rows=request.n_rows)   # (n_rows, n_outputs)
```

`predict` is the labelling step (`argmax` over the class columns, with the bundle's class list);
`decrypt` stops one level earlier and hands back the dequantised circuit outputs, which is what
you want for calibration or drift tracking. Both run on the client — the server's response is
ciphertext until it arrives.

*This snippet is not illustrative*: it was executed verbatim against a live
`uvicorn api.main:create_app --factory` on a compiled 4-bit logistic-regression bundle, and the
fixture row came back as `labels = [0]` with `scores = [0.895, 0.105]`. The refusals it
mentions were exercised in the same run (JSON body → 415, unregistered version → 404).

`X-Model-Version` in the response says which version answered, and `X-FHE-Execution-Ms` how
long the circuit took. Two refusals are deliberate and worth recognising: a JSON body returns
415 ("encrypt with `prepare_request`"), and a key generated for another version returns 409.

Development-time work uses the same host: `POST /api/experiments/{task}/run` → poll
`/api/jobs/{id}` → `POST /api/bundles/{task}/{version}/compile` → `POST /api/gates/…/evaluate`
→ `POST /api/registry/…/promote`. The interactive reference for all of it is `/docs`.

## Multi-dataset EDA (cohorts) and linkage

The single-partition EDA endpoints answer questions about one partition. The cohort layer
adds plaintext, client-side analysis for two or more partitions of the same task:
`api/cohort.py` (statistics), `api/linkage.py` (key discovery and exact joins),
`api/reports.py` (Markdown and LaTeX rendering), `api/report_plots.py` (matplotlib PDF
figures) and three routes in `api/routers/datasets.py`.

| Route | What it returns |
| :--- | :--- |
| `POST /api/datasets/{task}/compare` | `schema` + `overview` + `marginal` (per-feature omnibus tests, all unordered pairs, one BH/Holm family over feature×pair tests, K×K flagged/significant matrix, consolidated feature rows) and optional `joint` (correlation, energy/MMD, PERMANOVA, PCA) and `support` (ordered-pair kNN) blocks. |
| `POST /api/datasets/{task}/linkage` | `mode="discover"`: primary/composite keys, inclusion dependencies, renamed-column proposals. `mode="exact"` requires `left_key`/`right_key` and adds exact-join diagnostics (coverage, fan-out, conflicts, selection bias, leakage). |
| `GET /api/datasets/{task}/cohort-report` | The same payload rendered as Markdown (default), JSON (`fmt=json`), LuaLaTeX PDF (`fmt=pdf`; 503 without LuaLaTeX) or LaTeX source ZIP (`fmt=zip`, carrying figures and `results.json`). Optional `left`/`right`/`left_key`/`right_key` add the linkage section. |

**Statistical contract.**

* **Reference baseline.** `reference` defaults to `datasets[0]`; PSI uses decile bins from
  that reference. Every unordered pair is oriented toward the declared reference when it
  contains it, otherwise toward the earlier dataset in declaration order; the orientation is
  recorded per pair.
* **Multiplicity.** Pairwise marginal tests are adjusted as **one family over all
  feature×pair tests** (`bh` default; `holm`/`none` selectable), and the family size is
  returned. Per-feature omnibus tests form a separate corrected family. Joint permutation
  p-values are reported raw and labelled uncorrected.
* **Flags.** Numeric: PSI `>= 0.10` moderate / `>= 0.25` major; Cliff's delta `>= 0.147`
  small / `>= 0.33` medium (a Cliff's flag also requires the bootstrap CI to exclude zero).
  Categorical: Cramér's V and total variation thresholds with bootstrap CIs; thresholds are
  returned in the payload so a UI can relabel. A non-significant test is never rendered as
  "equal"; equivalence would need TOST-style bounds.
* **Chi-square guard.** When any expected count is below 5, a multivariate-hypergeometric
  Monte Carlo p-value replaces the asymptotic χ² (seeded, deterministic).
* **Joint block.** Correlation-matrix Frobenius difference with a row-label permutation
  p-value; energy distance and biased RBF-MMD² with permutation p-values; PERMANOVA-style
  K-way pseudo-F on Euclidean (all-numeric) or Gower (mixed) distances; joint PCA. PERMANOVA
  is explicitly a distance-geometry centroid test, not a pure covariance test: the
  correlated-shift fixture (identical marginals and centroids, opposite dependence) is
  caught by correlation/energy/MMD while marginals and PERMANOVA remain non-significant.
* **Support block.** Ordered-pair kNN novelty: leave-one-out source radius at the 95th
  percentile, target outside rate, nearest-distance quantiles and kNN-mean quantiles on
  complete-case numeric rows.
* **Linkage.** Same-task partners only. `discover_keys` reports primary-key statistics,
  exact two-column composite keys, directional inclusion dependencies (coverage, orphans,
  multiplicity, cardinality) and renamed-column proposals (name similarity + value-set
  overlap). `exact_join` reports match/orphan counts, fan-out, shared-column conflict matrix
  with bounded examples, matched-vs-unmatched selection bias (reusing the marginal
  comparison) and heuristic leakage flags. Fuzzy/probabilistic record linkage (blocking,
  comparators, Fellegi–Sunter) is deliberately deferred, and cross-task cohorts are deferred
  pending per-reference ACL tests.
* **Bounds.** Every block caps rows and features and records the caps, seed, bootstrap and
  permutation counts in `provenance`. Rows are sampled deterministically from `seed`, and
  per-column RNGs are derived from `(seed, column)` so feature order does not change results.
  Untestable columns return a structured `reason` rather than a nonexistent p-value.

**Privacy and ACL.** All three routes are plaintext, client-side development-time analysis;
nothing crosses the FHE boundary and no identifiers or joined rows are returned (only
aggregates and bounded conflict examples). Router-level `task_access` is unchanged: POST
routes need the `editor` role, GET needs `viewer`, and unauthenticated calls are 401 under
enforcement. `api/cohort.py`, `api/linkage.py` and the datasets router import neither
`concrete` nor `torch` at module scope (pinned by a static test).

### Measured (cohort layer)

One run of [`benchmarks/api_cohort.py`](https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/api_cohort.py)
on this host (CPython 3.11.15, linux; 500 rows × 4 features per partition, fixed seed,
100 joint permutations, LuaLaTeX present). Full record: `benchmarks/api_cohort.json`.

| Measurement | Value |
| :--- | ---: |
| `POST /compare`, 2 partitions, marginal only | 619.3 ms |
| — payload / tested family size / flagged pairs | 13.1 KB / 4 tests / 2 |
| `POST /compare`, 3 partitions + joint + support (100 permutations) | 2251.3 ms |
| — payload / pairwise family / support entries | 66.7 KB / 12 tests / 6 |
| `POST /linkage`, discover (parent 500 × child 300 rows) | 5.1 ms |
| `POST /linkage`, exact join + selection bias (bootstrap 50) | 36.0 ms |
| — joined rows / `status` conflicts / dependencies | 300 / 100 / 14 |
| `GET /cohort-report`, Markdown (with joint + linkage) | 744.4 ms |
| — Markdown characters | 7,293 |
| `GET /cohort-report`, ZIP source + figures + JSON | 862.2 ms |
| — ZIP bytes | 82.9 KB |
| `GET /cohort-report`, PDF (LuaLaTeX, two passes) | 24.1 s |
| — PDF bytes | 193.4 KB |

The dominant cost in the compare timings is the seeded bootstrap (200 replicates per
numeric feature) used for the Cliff's-delta / Cramér's-V / total-variation CIs and the
permutation loops in the joint block; the PDF time is LuaLaTeX's two-pass compile, not the
analysis (the ZIP path, which performs the same analysis and figures, is 0.86 s). These are
plaintext EDA timings, not circuit timings.

**Honest gaps (cohort layer).**

* Joint pairwise permutation p-values are uncorrected (separate family from the marginal
  correction).
* `compare_joint` and `analyze_support` use complete-case rows on selected numeric features;
  categorical columns enter only through PERMANOVA's Gower distance when mixed.
* Composite-key discovery is limited to two-column exact keys and skips the search when a
  single-column exact key already exists.
* Coverage/orphan summaries are structural; they cannot validate that a join is semantically
  correct.
* Report JSON/ZIP include all capped analysis rows; very large feature counts are bounded by
  `max_columns` rather than paginated.

## Measured

One run of [`benchmarks/api_flow.py`](https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/api_flow.py)
on this host (`linux/x86_64`, `concrete-ml 1.9.0` / `concrete-python 2.10.0`, 80 rows × 4
features, `n_bits=4`, 2-evaluation search, `LogisticRegression`). Full record:
`benchmarks/api_flow.json`.

| Measurement | Value |
| :--- | ---: |
| Partition upload (60–80 row CSV, incl. sha256) | 7.8 ms |
| EDA tier 2 payload | 13.7 ms |
| Search job (2 evaluations, cv=2, compile per fold) | 2.55 s |
| Compilation job (calibrate → compile → verify) | 2.03 s |
| — compilation itself (the stage's own counter) | 0.049 s |
| Gate evaluation (recompile + 5 verdicts) | 2.2 s |
| Client keygen | 1.11 s |
| Client encrypt, 5 rows | 10.0 ms (2.0 ms/row) |
| Ciphertext bytes per row | 360 B |
| Client decrypt, 5 rows | 4.3 ms |
| Serialized evaluation key | 64 B (linear circuit) |
| `preprocessor.joblib` / `client.zip` / `server.zip` | 946 B / 2.7 KB / 2.4 KB |
| Manifest (schema v2) | 7.4 KB |
| Client-specs archive | 5.2 KB |
| Circuit: max integer bit-width / PBS count | 12 bits / 0 |
| Accuracy clear vs simulated | 1.000 / 1.000 (Δ = 0.000) |
| Encrypted labels vs simulated (5 rows) | equal |

Two of those numbers are worth keeping in context: the evaluation key is 64 bytes only because
this circuit is linear (tree circuits generate megabyte-scale bootstrap keys — see
`benchmarks/p6_serving.json`), and the job latencies are dominated by interpreter startup and
a recompile, not by the circuit work.

Test-verified facts that are not timings:

* a tampered `server.zip` is refused by `verify_he_bundle` (fail-closed) and the HTTP route
  reports `verified: false` with the failing artifact named;
* an encrypted round trip reproduces the simulated decisions exactly for this linear 4-bit
  circuit (`tests/api/test_e2e_workflow.py`, marked `fhe_execute`);
* a second upload of an existing partition name is a 409, and a transform leaves the source
  partition's SHA-256 unchanged;
* promotion records the `os`/`arch`/`device` it checked, and refuses a circuit built for
  another architecture unless the caller asks for a record-only move.

## Deliberate non-goals

* **No plaintext `/predict`.** The migration guide maps SKSurrogate's route to
  `client-specs` + `predict-fhe`; there is no compatibility shim, because a shim would be the
  one endpoint that leaks features.
* **No server-side monitoring or row-level explanations.** Both need plaintext; the client SDK
  exposes them as hooks instead.
* **No multi-worker deployment.** The job manager is in-process, so `--workers 1` is the
  documented topology; scaling is by replicas with a shared registry, not by threads.
* **No automatic promotion.** Gates return verdicts; a human (or a script) promotes.

## Honest gaps

* **The control plane is single-process.** Job records, the log ring buffer and the runtime
  pool all live in the process. A second worker would each own half the jobs.
* **Only numeric matrices are searchable.** A partition with categorical feature columns is
  refused with the column names: categorical encoders are not wired into the search yet
  (`client_steps` supports scaling only). The pre-flight estimates the one-hot width a future
  encoder would produce.
* **Diagnostics pay a recompile.** Every explainability, fidelity, comparison and gate request
  reloads the bundle and recompiles (~2 s here). A circuit cache keyed by (version, inputset
  fingerprint) is the obvious next step; it is not implemented.
* **`serve_fhe` keeps keys in memory.** A restart drops them, which is fine for one bundle and
  a few clients, and wrong for a fleet.
* **PDF reports need LuaLaTeX on the host.** The Markdown/JSON/ZIP exports do not, and the
  container image does not install TeX by default (the plan's LuaLaTeX image is a separate
  build target that has not been added here).
* **The legacy dashboard is a compatibility surface.** The Phase-6 single-file dashboard now
  lives at `webui/legacy/index.html` (it polls, and talks to the `legacy` router:
  `GET/POST /api/experiments`, `GET /api/registry/{task}/{version}`). It is kept as the no-build
  fallback when `webui/dist` is absent; the React SPA that replaces it — including the Jobs
  page's `/api/jobs/{id}/stream` WebSocket — is documented in `webui-design.md`.
* **The hybrid plane has no page.** `/api/hybrid/<model>/…` is concrete's own protocol
  (documented on the Phase 6b page), mounted rather than re-described; only the mount point
  and the key directory are ours.
