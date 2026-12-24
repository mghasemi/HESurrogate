# Federation benchmark (F6.5)

Regenerated from `benchmarks/p9_federation.json` by `benchmarks/p9_federation.py`; all numbers are measured on this host.

- Python 3.11.15, numpy 1.26.4, seed 0, 4 features, 2 rows per client

## Aggregation by strategy

| Configuration | Strategy | Family | Status | Time (s) | Parties | DP |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| mean_linear | mean | linear | ok | 0.000098 | 2 | DP: none |
| sample_weighted_linear | sample_weighted | linear | ok | 0.000068 | 2 | DP: none |
| forest_union | forest_union | tree | ok | 0.000272 | 2 | DP: none |
| mean_linear_dp | mean | linear | ok | 0.000446 | 2 | DP: ε=1.0, δ=1e-05 |
| forest_union_dp | forest_union | tree | failed | 0.000072 | — | AggregationError: DP is not supported for strategy 'forest_union' in v1: no DP tree mechanism is implemented |
| mean_tree_cards | mean | tree | failed | 0.000061 | — | AggregationError: strategy 'mean' averages parameters of one family (['linear', 'torch_state']); got families ['tree'] — use 'forest_union' for tree cards |
| sample_weighted_linear_no_weights | sample_weighted | linear | failed | 0.000022 | — | AggregationError: strategy 'sample_weighted' needs weights as a mapping party_id -> positive float |

## DP overhead

| Quantity | Value |
| :--- | ---: |
| non-DP mean (s) | 0.000098 |
| DP mean (s) | 0.000446 |
| overhead (s) | 0.000348 |
| ratio | 4.551 |

DP block: `ε=1.0, δ=1e-05, clip=1.0`, sensitivity 1.0, σ=3.7306, achieved ε=1.0000, δ(σ)≤δ: True.

## Compile + predict cost (aggregated mean linear model)

| Quantity | Value |
| :--- | ---: |
| compile (s) | 0.0497 |
| keygen (s) | 0.0003 |
| simulate 2 rows (s) | 0.040052 |
| execute 1 row (s) | 0.0043 |
| PBS / max bit-width | 0 / 11 |
| simulate vs execute labels agree | True |

## Serving bundle (two independent clients)

| Quantity | Value |
| :--- | ---: |
| compile / register (s) | 0.4470 / 0.0296 |
| PBS count | 36 |
| bundle bytes (client.zip / preprocessor / quantized / server.zip) | 4853 / 946 / 6837 / 3261 |
| client-a keygen (s) | 0.4501 |
| client-a evaluation-key bytes | 37731224 |
| client-a encrypt per row (s) | 0.0541, 0.0707 |
| client-a HTTP round-trip per row (s) | 1.2431, 0.1282 |
| client-a decrypt per row (s) | 0.0011, 0.0012 |
| client-a labels vs simulate | True ([1, 1]) |
| client-b keygen (s) | 0.5564 |
| client-b evaluation-key bytes | 37731224 |
| client-b encrypt per row (s) | 0.0572, 0.0699 |
| client-b HTTP round-trip per row (s) | 0.2684, 0.1432 |
| client-b decrypt per row (s) | 0.0011, 0.0012 |
| client-b labels vs simulate | True ([1, 1]) |

## Evaluation-key load (F5.3 cache)

| Quantity | Value |
| :--- | ---: |
| deserialize median (s) | 0.0484 |
| server.run first (miss) (s) | 0.3428 |
| server.run cached (s) | 0.2170 |
| cached/first ratio | 0.633 |
| cache stats | `{"bytes": 37731224, "enabled": true, "entries": 1, "evictions": 0, "hits": 1, "limit_bytes": 268435456, "misses": 1, "skips": 0}` |

The first request also loads/warms the runtime, so the standalone deserialize median is the key-parse share to quote.
