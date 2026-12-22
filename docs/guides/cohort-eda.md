# Multi-dataset cohort EDA: compare, link, report

HESurrogate's single-partition EDA answers questions about one partition. When a task has
two or more partitions (or two datasets that are partitions of the same task), the cohort
layer answers three questions about the collection:

1. **How do the datasets differ?** — schema, marginals, dependence and feature-space
   support (`POST /api/datasets/{task}/compare`).
2. **How are they related?** — candidate keys, inclusion dependencies and exact-join
   diagnostics (`POST /api/datasets/{task}/linkage`).
3. **What is the evidence record?** — a deterministic Markdown report with JSON, LaTeX
   source ZIP and PDF exports (`GET /api/datasets/{task}/cohort-report`), also available as
   three pages in the Web UI (Dataset Compare, Dataset Linkage, Cohort Report).

Everything on this page is **plaintext, client-side, development-time EDA**. Nothing is
compiled, encrypted or sent across the FHE boundary; no FHE or encrypted-execution claim is
implied. The analysis endpoints operate on partitions of one task (same-task cohorts);
cross-task cohorts and fuzzy/probabilistic record linkage are not implemented.

---

## Quick start (API)

Start the control plane (see the README) and upload at least two partitions of a task:

```bash
curl -s -X POST http://localhost:8013/api/datasets/demo/partitions \
  -F name=train -F target=y -F file=@train.csv
curl -s -X POST http://localhost:8013/api/datasets/demo/partitions \
  -F name=test -F file=@test.csv
```

### Compare

```bash
curl -s -X POST http://localhost:8013/api/datasets/demo/compare \
  -H 'Content-Type: application/json' \
  -d '{
    "datasets": ["train", "test"],
    "reference": "train",
    "correction": "bh",
    "alpha": 0.05,
    "include_joint": true,
    "include_support": true,
    "n_permutations": 100,
    "seed": 0
  }'
```

Request fields (all optional except `datasets`): `reference` (defaults to `datasets[0]`),
`features` (restrict the feature set), `target` (override the task target; the task config
must define one otherwise), `alpha` (default 0.05), `correction` (`bh` default, `holm`,
`none`), `max_rows` (default 5000; `null` disables the row cap), `max_columns` (default 50),
`seed` (default 0), `include_joint` / `include_support` (default false), `n_permutations`
(default 200), `kernel_max_rows` (default 300), `support_max_rows` (default 500).

Response shape:

| Key | Contents |
| :--- | :--- |
| `mode` | Always `"plaintext"`. |
| `task_name`, `datasets`, `reference`, `target`, `generated_at` | Scope and timestamp. |
| `overview` | Per-dataset row/column counts, duplicate rows and rate, schema hash. |
| `schema` | Common/union/only columns, type mismatches, missingness rates, target composition + total variation vs reference, numeric ranges + deciles + outside-reference share, provenance. |
| `marginal` | `omnibus` rows, `pairwise.pairs`, `pairwise.matrix` ($K\times K$ flagged/significant counts), consolidated `features`, `flags`, thresholds, family sizes, caveats. |
| `joint` (optional) | `correlations`, `distance` (energy + RBF-MMD), `permanova`, `pca`, provenance. |
| `support` (optional) | `support` ordered-pair kNN rows and provenance. |
| `provenance` | Schema/marginal provenance plus declared `mode`. |

### Linkage

```bash
# Discover keys, inclusion dependencies and renamed-column proposals
curl -s -X POST http://localhost:8013/api/datasets/demo/linkage \
  -H 'Content-Type: application/json' \
  -d '{"left": "parent", "right": "child", "mode": "discover"}'

# Exact-join diagnostics on explicit keys (string or list for composite keys)
curl -s -X POST http://localhost:8013/api/datasets/demo/linkage \
  -H 'Content-Type: application/json' \
  -d '{
    "left": "parent", "right": "child", "mode": "exact",
    "left_key": "id", "right_key": "id",
    "max_examples": 5, "selection_bias_bootstrap": 50, "seed": 0
  }'
```

Body fields: `left`, `right` (partition names), `mode` (`discover` or `exact`), optional
`columns` (candidate columns), `left_key`/`right_key` (single name or list; required for
`exact`), optional `target`, `numeric_tolerance` (default 0), `max_examples` (default 5),
`selection_bias_bootstrap` (default 50), `max_bias_columns` (default 10), `seed` (default
0). `keys` is always present; `join` is non-null in `exact` mode.

### Cohort report

```bash
# Markdown (default fmt=md)
curl -s "http://localhost:8013/api/datasets/demo/cohort-report?datasets=train,test&include_joint=true" \
  -o cohort.md
# JSON: {"markdown": ..., "payload": ..., "mode": "plaintext"}
curl -s "http://localhost:8013/api/datasets/demo/cohort-report?datasets=train,test&fmt=json" \
  -o cohort.json
# LaTeX source + figures + results.json + style assets
curl -s "http://localhost:8013/api/datasets/demo/cohort-report?datasets=train,test&fmt=zip" \
  -o cohort.zip
# PDF compiled with LuaLaTeX (503 if LuaLaTeX is not on PATH)
curl -s "http://localhost:8013/api/datasets/demo/cohort-report?datasets=train,test&fmt=pdf" \
  -o cohort.pdf
```

`datasets` is a comma-separated list (at least two, no duplicates). The query accepts the
same analysis options as `compare` (`reference`, `target`, `correction`, `alpha`, `seed`,
`max_rows`, `max_columns`, `include_joint`, `include_support`, `n_permutations`,
`kernel_max_rows`, `support_max_rows`) plus optional linkage fields `left`, `right`,
`left_key`, `right_key` (comma-separated composite keys; both keys or neither). The JSON
payload is the single source: Markdown, LaTeX, figures and ZIP are rendered from it, and the
Markdown renderer is deterministic for a given payload.

The ZIP archive contains `report.tex`, `report.md`, `results.json`, the generated figures
(`figures/cohort-pairwise-matrix.pdf`, `figures/cohort-top-effects.pdf`, and
`figures/cohort-pca.pdf` when PCA is available), the style/template assets and a
`README.txt` stating the LuaLaTeX build requirements.

---

## Web UI

The three pages live under **1. Data** in the sidebar and are served by the FastAPI control
plane from `webui/dist`:

| Page | Route | What it does |
| :--- | :--- | :--- |
| Dataset Compare | `/compare` | Select 2+ partitions (defaults to `train` + preferred `validation`/`val`/`calibration`/`test`), reference, correction/alpha/seed/row/column caps; toggle joint/support and permutations. Renders overview, schema, marginal tables and K×K matrix, joint/support cards, provenance and caveats. |
| Dataset Linkage | `/linkage` | Choose left/right partitions, `discover` or `exact` mode, optional candidate columns and comma-separated composite keys, tolerance/caps; renders key statistics, inclusion dependencies, renamed proposals, join stats, conflict matrix + examples, selection-bias cards and leakage flags. |
| Cohort Report | `/cohort-report` | Same analysis controls + an optional linkage section; **Generate Markdown preview** renders the report text, **Download .md** saves it client-side, **Download source .zip** and **Download .pdf** fetch the exports. |

All three pages show a plaintext/no-FHE-claim banner; table bodies are capped at 25 rows
with a note, the report preview is raw Markdown in a `<pre>`, and downloads use the current
form parameters (the `.md` button downloads the previewed text). See
{doc}`../webui-design` P9 for the tests and measured live smoke run.

---

## What the comparison computes

### Schema comparison

Per dataset: row/column counts, duplicate rows and rate, schema hash, missingness rates;
common/union/only columns; coarse type mismatches; target composition, class shares and
total variation against the reference; numeric min/max/finite counts, deciles and the share
of values outside the reference bracket (an FHE input-bracket advisory).

### Marginal tests (numeric and categorical)

For every unordered pair, on each shared feature (numeric or categorical, with too-few
values or too-many levels reported as a structured `reason`):

* **Numeric**: two-sample Kolmogorov–Smirnov, population stability index (PSI) with decile
  bins from the reference baseline,
  $$\mathrm{PSI} = \sum_{i} (p_i - q_i)\ln\frac{p_i}{q_i},$$
  Wasserstein-1 distance, Cliff's $\delta$ from the Mann–Whitney statistic, and a
  Hodges–Lehmann shift with a seeded bootstrap confidence interval.
* **Categorical**: Pearson $\chi^2$ with Cramér's $V$; when any expected count is below 5 the
  asymptotic p-value is replaced by a seeded multivariate-hypergeometric Monte Carlo p-value.
  Total variation $\mathrm{TV} = \tfrac{1}{2}\sum_i |p_i - q_i|$, Jensen–Shannon divergence
  and the unseen-category rate are reported alongside.
* **Flags**: pre-registered effect-size thresholds, returned in the payload so consumers can
  relabel them:

  | Measure | Small / moderate | Medium / major |
  | :--- | :--- | :--- |
  | PSI | 0.10 (`psi_moderate`) | 0.25 (`psi_major`) |
  | Cliff's $\delta$ | 0.147 (`cliffs_delta_small`) | 0.33 (`cliffs_delta_medium`) |
  | Cramér's $V$ | 0.10 (`cramers_v_small`) | 0.30 (`cramers_v_medium`) |
  | Total variation | 0.10 (`total_variation_small`) | 0.25 (`total_variation_medium`) |

  Cliff's $\delta$, Cramér's $V$ and total variation also require their bootstrap CI to
  exclude zero; PSI is descriptive and uses thresholds without a CI.

**Multiplicity.** Pairwise marginal p-values are adjusted as **one family over every
feature × pair test** (`bh` by default, `holm` or `none` selectable) and the resulting
`family_size` is returned. Per-feature omnibus tests (Kruskal–Wallis with $\varepsilon^2$
for numeric; $\chi^2$/Cramér's $V$ for categorical) form a separate corrected family
(`omnibus_family_size`). Joint permutation p-values are reported raw and labelled
uncorrected. A non-significant test is **not** evidence of equality — equivalence would need
explicit bounds (e.g. TOST).

### Joint structure (optional, `include_joint=true`)

On complete-case numeric rows (or all common features for PERMANOVA/Gower):

* **Correlations**: per pair, the Frobenius norm of the Pearson correlation-matrix
  difference, the largest absolute entry difference (with the top diverging features), and a
  seeded row-label permutation p-value.
* **Distance**: two-sample energy distance and biased RBF kernel $\mathrm{MMD}^2$ with the
  median-heuristic bandwidth on pooled standardized features, each with a seeded
  permutation p-value.
* **PERMANOVA**: one $K$-way pseudo-$F$ on Euclidean distances (all-numeric features,
  z-scored) or Gower distances (mixed features) with a label-permutation p-value. It tests
  distance-geometry centroid differences and is **not** a pure covariance-equality test; it
  can react to dispersion.
* **PCA**: joint PCA loadings/scores (up to two components) on pooled standardized
  features, with a fixed sign convention.

### Support and novelty (optional, `include_support=true`)

For every ordered pair (source, target), on common numeric features standardized with pooled
mean/SD (complete-case, deterministically row-capped): leave-one-out nearest-neighbour
distances in the source define the 95th-percentile support radius; the entry reports the
fraction of target rows outside that radius (`outside_rate`), target-to-source nearest
distance quantiles, and quantiles of the mean distance to the $k$ nearest source rows
(default $k=5$). These describe feature-space support only and are sensitive to scaling and
the row cap.

---

## Linkage diagnostics

### Key discovery (`mode="discover"`)

* **Primary keys**: per column and side, null rows/rate, distinct count, uniqueness rate,
  duplicate rows, max/mean rows per key, and exact-key/candidate badges.
* **Composite keys**: candidate two-column exact keys (skipped when a single-column exact key
  already exists).
* **Inclusion dependencies**: directional child → parent pairs with coverage, orphan rows and
  rate, distinct counts, Jaccard overlap, cardinality class (`1:1`, `1:N`, `N:1`, `M:N`),
  and child/parent key uniqueness and multiplicity.
* **Renamed-column proposals**: pairs with high name similarity
  ($\ge 0.6$ `SequenceMatcher` ratio) or high value overlap ($\ge 0.8$ with at least one
  shared value), with the name similarity, value overlap and Jaccard reported for review.

### Exact join (`mode="exact"`)

Given a key name or list of names per side:

* **Coverage**: matched/unmatched (orphan) rows and rates per side; null keys are excluded
  from matching and counted separately; duplicate-key rows are counted; `cardinality`
  describes the left:right key relationship.
* **Fan-out**: max and mean rows per matched left/right row; `one_to_one` indicates whether
  the matched subset is one-to-one.
* **Conflict matrix**: one row per shared non-key column: comparable rows (both non-null),
  exact/near-exact agreement within `numeric_tolerance`, conflicts, agreement rate,
  null-mismatch rows, both-null rows, and up to `max_examples` deterministic conflict
  examples.
* **Selection bias**: per side, a marginal comparison (BH-corrected) of numeric non-key
  features between matched and unmatched rows, with flagged features listed.
* **Leakage flags**: join keys marked as non-features, plus columns flagged as identifiers,
  the target column, near-perfect target correlates or target encoders. Heuristics flag
  candidates for review — a high match rate does not validate a join semantically.

Fuzzy/probabilistic record linkage (blocking, comparators, Fellegi–Sunter) is deliberately
not offered.

---

## Reading the report

The Markdown report (and every export) has the same section order:

1. **Overview** and **Schema** (type mismatches, missingness, target composition, numeric
   brackets);
2. **Marginal comparison** (omnibus table, pairwise K×K matrix, consolidated features,
   flagged pairs);
3. **Joint structure** (when requested);
4. **Support and novelty** (when requested);
5. **Linkage** (when requested: inclusion dependencies, renamed proposals, exact-join
   diagnostics, conflicts, leakage);
6. **Claims and limitations**;
7. **Provenance** (seed, caps, bootstrap/permutation counts, timestamps).

The report never reads a clock for rendering: it echoes the payload's `generated_at`, so
re-rendering an identical payload is byte-identical. Every table is bounded and states what
the analysis does *not* establish; read the Claims/limitations section before citing a
non-significant result as "no difference".

For one measured run of these endpoints and the report exports (latencies, payload sizes,
fixture shape), see the cohort measured table in {doc}`../api-design` and
`benchmarks/api_cohort.json` (`benchmarks/api_cohort.py` regenerates it).

---

## Limits and interpretation caveats

* **Plaintext only**: no model is trained, compiled or executed; no FHE/encrypted claim is
  made. Only advisory FHE pre-flight warnings (a separate endpoint) touch FHE concerns.
* **Same-task cohorts only**: all datasets are partitions of one task; cross-task references
  are deferred pending per-reference ACL tests.
* **Joint p-values are uncorrected** (a separate family from the marginal correction).
* **PERMANOVA is a centroid/distance test**, not a pure covariance test; pair it with the
  correlation/energy/MMD results.
* **PSI is descriptive** (thresholds without a CI); bootstrap CIs back the other flags.
* **Support/novelty and joint blocks use complete-case rows** on selected numeric features
  (categoricals enter only through PERMANOVA's Gower distance when mixed).
* **Linkage is structural and exact**: composite keys are limited to two columns in
  discovery, exact joins require explicit keys, and fuzzy linkage is absent; coverage
  summaries cannot validate semantic correctness.
* **Row caps are real**: rows are sampled deterministically from `seed`, per-column RNGs are
  derived from `(seed, column)` so feature order does not change results, and the caps are
  recorded in `provenance`. Untestable columns return structured reasons rather than p-values.
* **Report PDFs need LuaLaTeX** on `PATH`; the PDF route returns 503 otherwise (Markdown and
  ZIP do not need it). The ZIP carries the LaTeX source, Markdown, `results.json`, figures
  and styles; a real cohort PDF compile takes tens of seconds.
* **Auth/ACL**: routes use the existing task access rules (POST needs editor, GET needs
  viewer; 401/403 under enforcement).
