(benchmark-protocol)=


# The Honest FHE Benchmark — measured results

Protocol v1.0.1 (`protocol_sha256` `9d8c55eb3f3e71d2a3ed09828d234482b167e083db17fdd5cc5454aa429036d1`), measured 2026-12-26 on `Linux/x86_64` with `3.11.15`. Pinned stack: concrete-ml 1.9.0, concrete-python 2.10.0, numpy 1.26.4, scikit-learn 1.5.0, pandas 2.0.3, xgboost 1.6.2, torch 2.3.1+cpu, SKSurrogate 0.8.2. Every number names the mode that produced it: `float` (unquantised reference), `clear` (quantised graph, FHE disabled), `simulate` (`fhe="simulate"` compiled-circuit replay) or `execute` (encrypted client/server round trip).

Protocol pre-registration: [`benchmarks/DESIGN.md`](https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/DESIGN.md). Archived on Zenodo: DOI [`10.5281/zenodo.25669296`](https://doi.org/10.5281/zenodo.25669296) (record 25669296, version 1.0.1, source commit `35e7780`). Raw measurements are in [`benchmarks/honest_benchmark.json`](https://github.com/mghasemi/HESurrogate/blob/main/benchmarks/honest_benchmark.json).

## Headline (primary endpoint)

Primary endpoint: sealed-test `balanced_accuracy` (classification) / `R²` (regression) of each arm's finalist in **`fhe="simulate"`** mode (first of the two pre-registered compiles). Paired difference Δ = HESurrogate − Baseline on identical splits.

| dataset | task | Baseline | HESurrogate | Δ | outcome | baseline family | HESurrogate family |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| breast_cancer | classification | 0.9766 | 0.9641 | -0.0125 | scored | LogisticRegression | LogisticRegression |
| wine | classification | 0.9524 | 0.9683 | +0.0159 | scored | LogisticRegression | LogisticRegression |
| iris | classification | 0.9778 | 0.9333 | -0.0444 | scored | LogisticRegression | LogisticRegression |
| synthetic_binary | classification | 0.9254 | 0.8390 | -0.0865 | scored | LogisticRegression | DecisionTreeClassifier |
| diabetes | regression | 0.5704 | 0.5661 | -0.0043 | scored | Ridge | Ridge |
| friedman1 | regression | 0.7042 | 0.7110 | +0.0068 | scored | Ridge | Ridge |
| friedman2 | regression | 0.9610 | 0.8487 | -0.1124 | scored | DecisionTreeRegressor | Ridge |
| synthetic_linear | regression | 0.9813 | 0.9983 | +0.0170 | scored | Ridge | Ridge |

Pooled over 8/8 scored datasets: mean Δ **-0.0275**, median Δ **-0.0084**, W/T/L **3/0/5**, bootstrap 95% CI **[-0.0606, 0.0024]** (10,000 resamples, seed 20261101). Failures: **0**. Decision rule (pre-registered): superiority is reported only if the CI lies strictly above 0; **H1 conclusion: no evidence of superiority**.
By task — classification (n=4): mean Δ -0.0319, median Δ -0.0285; regression (n=4): mean Δ -0.0232, median Δ 0.0013.

## Finalist table (held-out test + circuit cost + encrypted round trip)

| dataset | task | arm | finalist | family | n_bits | float | clear | sim (r0) | sim (r1) | bit width | PBS | key material | compile s | keygen s | eval-key bytes | ct bytes/row | exec eval ms | exec round trip ms | encrypted |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| breast_cancer | classification | baseline | ok | LogisticRegression | 4 | 0.9766 | 0.9766 | 0.9766 | 0.9766 | 10 | 0 | 0 B | 0.161 | 1.708 | 64 B | 984 B | 56.98 | 225.24 | ok |
| breast_cancer | classification | hesurrogate | ok | LogisticRegression | 6 | 0.9563 | 0.9641 | 0.9641 | 0.9641 | 13 | 0 | 0 B | 0.097 | 1.105 | 64 B | 984 B | 20.67 | 39.40 | ok |
| wine | classification | baseline | ok | LogisticRegression | 4 | 0.9841 | 0.9683 | 0.9524 | 0.9524 | 8 | 0 | 0 B | 0.080 | 2.102 | 64 B | 576 B | 102.49 | 133.78 | ok |
| wine | classification | hesurrogate | ok | LogisticRegression | 7 | 0.9841 | 0.9841 | 0.9683 | 0.9683 | 14 | 0 | 0 B | 0.077 | 1.446 | 64 B | 576 B | 58.12 | 64.85 | ok |
| iris | classification | baseline | ok | LogisticRegression | 4 | 0.9333 | 0.9778 | 0.9778 | 0.9778 | 9 | 0 | 0 B | 0.079 | 1.917 | 64 B | 360 B | 76.61 | 87.83 | ok |
| iris | classification | hesurrogate | ok | LogisticRegression | 8 | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 17 | 0 | 0 B | 0.074 | 1.450 | 64 B | 360 B | 77.77 | 81.53 | ok |
| synthetic_binary | classification | baseline | ok | LogisticRegression | 4 | 0.9084 | 0.9254 | 0.9254 | 0.9254 | 9 | 0 | 0 B | 0.276 | 3.081 | 64 B | 600 B | 35.61 | 50.68 | ok |
| synthetic_binary | classification | hesurrogate | ok | DecisionTreeClassifier | 7 | 0.8390 | 0.8390 | 0.8390 | 0.8425 | 9 | 11 | 982.1 MiB | 0.804 | 2.336 | 41.6 MiB | 600 B | 549.61 | 649.28 | ok |
| diabetes | regression | baseline | ok | Ridge | 4 | 0.5691 | 0.5704 | 0.5704 | 0.5704 | 9 | 0 | 0 B | 0.106 | 1.801 | 64 B | 504 B | 42.24 | 51.68 | ok |
| diabetes | regression | hesurrogate | ok | Ridge | 6 | 0.5725 | 0.5661 | 0.5661 | 0.5661 | 12 | 0 | 0 B | 0.086 | 1.413 | 64 B | 504 B | 29.28 | 37.14 | ok |
| friedman1 | regression | baseline | ok | Ridge | 4 | 0.7107 | 0.7042 | 0.7042 | 0.7042 | 10 | 0 | 0 B | 0.135 | 2.766 | 64 B | 504 B | 33.78 | 43.35 | ok |
| friedman1 | regression | hesurrogate | ok | Ridge | 7 | 0.7109 | 0.7110 | 0.7110 | 0.7110 | 16 | 0 | 0 B | 0.104 | 1.315 | 64 B | 504 B | 27.63 | 35.66 | ok |
| friedman2 | regression | baseline | ok | DecisionTreeRegressor | 4 | 0.9680 | 0.9610 | 0.9610 | 0.9610 | 6 | 442 | 961.1 MiB | 0.722 | 3.116 | 47.9 MiB | 360 B | 1292.54 | 1707.81 | ok |
| friedman2 | regression | hesurrogate | ok | Ridge | 5 | 0.8511 | 0.8487 | 0.8487 | 0.8487 | 12 | 0 | 0 B | 0.072 | 1.024 | 64 B | 360 B | 16.80 | 20.14 | ok |
| synthetic_linear | regression | baseline | ok | Ridge | 4 | 0.9983 | 0.9813 | 0.9813 | 0.9813 | 9 | 0 | 0 B | 0.176 | 2.740 | 64 B | 456 B | 38.97 | 49.63 | ok |
| synthetic_linear | regression | hesurrogate | ok | Ridge | 8 | 0.9983 | 0.9983 | 0.9983 | 0.9983 | 17 | 0 | 0 B | 0.104 | 1.588 | 64 B | 456 B | 26.04 | 34.32 | ok |

`exec eval ms` is measured `fhe="execute"` server evaluation per row (`X-FHE-Execution` analogue); `exec round trip ms` adds client encrypt + decrypt. `key material` is the theoretical `circuit.statistics` sum (bootstrap + keyswitch keys), not a keygen measurement; `eval-key bytes` is the measured serialized evaluation key from the first keygen. PBS and bit width come from the compiled `Circuit`. The two `sim` columns are the two independent finalist compiles (compile-time dispersion). `—` means not measured or failed.

## Simulation-to-execution divergence

Measured on `sorted(test_idx)[:5]` rows with two independent keygens per finalist; comparisons are against the same finalist's `fhe="simulate"` outputs. Label agreement is a fraction of the 5 rows; probability/regression differences are max absolute gaps; regression relative gaps divide by max(|simulate|, 1e-9).

| dataset | arm | keygen | sim↔exec label agreement | clear↔exec label agreement | max prob abs Δ | max abs Δ (reg) | max rel Δ (reg) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| breast_cancer | baseline | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| breast_cancer | baseline | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| breast_cancer | hesurrogate | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| breast_cancer | hesurrogate | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| wine | baseline | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| wine | baseline | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| wine | hesurrogate | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| wine | hesurrogate | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| iris | baseline | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| iris | baseline | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| iris | hesurrogate | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| iris | hesurrogate | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| synthetic_binary | baseline | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| synthetic_binary | baseline | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| synthetic_binary | hesurrogate | 0 | 1.000 | 1.000 | 0.000000 | — | — |
| synthetic_binary | hesurrogate | 1 | 1.000 | 1.000 | 0.000000 | — | — |
| diabetes | baseline | 0 | — | — | — | 0.000000 | 0.000000 |
| diabetes | baseline | 1 | — | — | — | 0.000000 | 0.000000 |
| diabetes | hesurrogate | 0 | — | — | — | 0.000000 | 0.000000 |
| diabetes | hesurrogate | 1 | — | — | — | 0.000000 | 0.000000 |
| friedman1 | baseline | 0 | — | — | — | 0.000000 | 0.000000 |
| friedman1 | baseline | 1 | — | — | — | 0.000000 | 0.000000 |
| friedman1 | hesurrogate | 0 | — | — | — | 0.000000 | 0.000000 |
| friedman1 | hesurrogate | 1 | — | — | — | 0.000000 | 0.000000 |
| friedman2 | baseline | 0 | — | — | — | 0.000000 | 0.000000 |
| friedman2 | baseline | 1 | — | — | — | 0.000000 | 0.000000 |
| friedman2 | hesurrogate | 0 | — | — | — | 0.000000 | 0.000000 |
| friedman2 | hesurrogate | 1 | — | — | — | 1.005524 | 0.001155 |
| synthetic_linear | baseline | 0 | — | — | — | 0.000000 | 0.000000 |
| synthetic_linear | baseline | 1 | — | — | — | 0.000000 | 0.000000 |
| synthetic_linear | hesurrogate | 0 | — | — | — | 0.000000 | 0.000000 |
| synthetic_linear | hesurrogate | 1 | — | — | — | 0.000000 | 0.000000 |

## Pareto frontier (development-CV score vs circuit cost)

Non-dominated point counts per dataset (pairs defined in `DESIGN.md` §7; scores are development-CV values recorded during search, sealed test is not used). The full point lists are in `honest_benchmark.json` under each dataset's `frontier`.

| dataset | objective pair | baseline front pts | HESurrogate front pts |
| :--- | :--- | :--- | :--- |
| breast_cancer | accuracy_vs_latency | 2 | 3 |
| breast_cancer | accuracy_vs_bit_width | 5 | 5 |
| breast_cancer | accuracy_vs_bootstraps | 1 | 1 |
| breast_cancer | accuracy_vs_key_material | 1 | 1 |
| wine | accuracy_vs_latency | 2 | 5 |
| wine | accuracy_vs_bit_width | 4 | 5 |
| wine | accuracy_vs_bootstraps | 3 | 1 |
| wine | accuracy_vs_key_material | 3 | 1 |
| iris | accuracy_vs_latency | 3 | 3 |
| iris | accuracy_vs_bit_width | 4 | 4 |
| iris | accuracy_vs_bootstraps | 1 | 1 |
| iris | accuracy_vs_key_material | 1 | 1 |
| synthetic_binary | accuracy_vs_latency | 3 | 5 |
| synthetic_binary | accuracy_vs_bit_width | 4 | 4 |
| synthetic_binary | accuracy_vs_bootstraps | 1 | 2 |
| synthetic_binary | accuracy_vs_key_material | 1 | 2 |
| diabetes | accuracy_vs_latency | 4 | 4 |
| diabetes | accuracy_vs_bit_width | 5 | 5 |
| diabetes | accuracy_vs_bootstraps | 1 | 1 |
| diabetes | accuracy_vs_key_material | 1 | 1 |
| friedman1 | accuracy_vs_latency | 3 | 2 |
| friedman1 | accuracy_vs_bit_width | 4 | 4 |
| friedman1 | accuracy_vs_bootstraps | 1 | 1 |
| friedman1 | accuracy_vs_key_material | 1 | 1 |
| friedman2 | accuracy_vs_latency | 3 | 3 |
| friedman2 | accuracy_vs_bit_width | 3 | 5 |
| friedman2 | accuracy_vs_bootstraps | 4 | 1 |
| friedman2 | accuracy_vs_key_material | 3 | 1 |
| synthetic_linear | accuracy_vs_latency | 1 | 2 |
| synthetic_linear | accuracy_vs_bit_width | 6 | 7 |
| synthetic_linear | accuracy_vs_bootstraps | 1 | 1 |
| synthetic_linear | accuracy_vs_key_material | 1 | 1 |

Latency in the frontier is `latency_ms_proxy` (simulated `fhe="simulate"` wall clock per row), never encrypted latency; key material is the theoretical `circuit.statistics` sum. Baseline points come from the pre-registered post-hoc `n_bits ∈ {2,3,4,5,6,8}` sweep over its selected plaintext pipeline; HESurrogate points are its deployed search trials (max bit width/PBS/key material across folds, mean latency proxy).

## Negative results and failure modes

- Baseline beat HESurrogate on `breast_cancer` (delta -0.0125 balanced_accuracy; baseline=LogisticRegression, HESurrogate=LogisticRegression).
- Baseline beat HESurrogate on `iris` (delta -0.0444 balanced_accuracy; baseline=LogisticRegression, HESurrogate=LogisticRegression).
- Baseline beat HESurrogate on `synthetic_binary` (delta -0.0865 balanced_accuracy; baseline=LogisticRegression, HESurrogate=DecisionTreeClassifier).
- Baseline beat HESurrogate on `diabetes` (delta -0.0043 r2; baseline=Ridge, HESurrogate=Ridge).
- Baseline beat HESurrogate on `friedman2` (delta -0.1124 r2; baseline=DecisionTreeRegressor, HESurrogate=Ridge).
- Baseline finalist on `friedman2` used 442 PBS (above the HESurrogate search budget of 128) and beat HESurrogate (delta -0.1124).
- Simple linear family selected by the baseline arm on: `breast_cancer` (LogisticRegression), `wine` (LogisticRegression), `iris` (LogisticRegression), `synthetic_binary` (LogisticRegression), `diabetes` (Ridge), `friedman1` (Ridge), `synthetic_linear` (Ridge).
- Simple linear family selected by the hesurrogate arm on: `breast_cancer` (LogisticRegression), `wine` (LogisticRegression), `iris` (LogisticRegression), `diabetes` (Ridge), `friedman1` (Ridge), `friedman2` (Ridge), `synthetic_linear` (Ridge).
- Compile-time simulation dispersion on `synthetic_binary` (hesurrogate): repeat_0=0.8390, repeat_1=0.8425.
- Simulation-vs-execution regression divergence on `friedman2` (hesurrogate, keygen 1): max abs diff 1.0055.

## Interpretation rules and limitations

- **Simulation is not encryption.** The primary endpoint is `fhe="simulate"` for both arms; encrypted execution is reported separately on 5 rows and 2 keygens.
- **HESurrogate is budget-constrained.** Its finalists satisfy `max_bit_width=24` and `max_bootstrap_count=128`; the baseline post-hoc compile has no circuit budget, so the baseline may select circuits the HESurrogate arm would reject.
- **Compile-time nondeterminism.** Each finalist was compiled twice; the two `sim` columns above show the dispersion. Search candidates were compiled once per fold by the frozen protocol.
- **Small n.** 8 datasets (4 classification, 4 regression); the pooled CI is descriptive and no significance claim is made.
- **Hyperparameter budget.** 20 trials per dataset per arm (5 per model family) × 3 folds; 4 model families per task; see `DESIGN.md` §5.
- **Failures are results.** Any compile, bundle or execution failure is recorded above and in the JSON, never dropped.

- **Archive.** Raw results, scripts and environment manifests are archived on Zenodo with DOI [`10.5281/zenodo.25669296`](https://doi.org/10.5281/zenodo.25669296).
