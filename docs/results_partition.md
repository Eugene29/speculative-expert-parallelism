# Token-location-aware expert placement (top-pair greedy vs fixed-vertex hypergraph)

**Question:** The previous preemptive partition (Kernighan–Lin bisection of the co-activation graph, `kl-bisection`)
ignores where tokens start. Does a placement that also uses token location cut inter-node alltoall traffic and time?

**Data:** `logs/2026-10-16_14-07-50` (Qwen3.6-35B-A3B, 8 ranks × 4096 tokens, top-8 of 256 experts, one forward).
Tokens start on the same ranks as in `premptive_partition.py` (each recording is sharded when world > 8). 4 GPUs per node,
each rank holds 256/world experts.

## Placements compared

| name | idea | sees token location? |
|---|---|---|
| `contiguous` | expert e on slot e | no |
| `kl-bisection` | previous approach: KL bisection of the pairwise co-activation graph. Always 2 halves, even at N > 2 | no |
| `top-pair` | **your greedy:** walk pairs by co-activation count. A new pair goes to the node with the most tokens using both; a pair with one expert already placed pulls the other expert onto that node (falls back to the best node with room) | yes |
| `hypergraph-kway` | KaHyPar k-way partition, one hyperedge per token over its experts (connectivity objective) | no |
| `fixed-vertex` | **new:** same, plus one *terminal vertex per node pinned to that node*, and every token's hyperedge also contains its node's terminal. Then exact swap refinement | yes |
| `location-assign` | min-cost assignment, where cost(e, n) = tokens that use e and are not on n | yes, ignores co-activation |

**Why fixed vertices solve the "where are the tokens" problem.** With the terminal in each hyperedge, a token's
(parts spanned − 1) is exactly the number of remote nodes it has to reach. That is exactly its RBD stage-1 inter-node
row count, so the partition objective equals the traffic we care about. For the *plain* alltoall the objective is even
simpler: linear in the placement, with co-activation playing no role. `location-assign` therefore solves plain-alltoall
inter-node volume exactly, in polynomial time.

Within a node, every new placement spreads experts over GPUs by greedy load balancing. `contiguous` and `kl-bisection`
keep their original mapping, so they reproduce the earlier numbers exactly.

## Offline traffic (`benchmark/all2all/placement.py`, `fixed_vertex.py`)

Each placement is fit on the first half of every rank's tokens and evaluated on the second half (held-out). The table
shows the mean over layers 0, 4, …, 36 (`docs/partition/traffic_fixed_vertex.csv`). Change is relative to `kl-bisection`.

**RBD stage-1 inter-node rows** (the only dispatch stage that crosses the network):

| placement | N=2 | N=4 | N=8 |
|---|---|---|---|
| contiguous | +26% | +33% | +22% |
| top-pair | **+10%** | −4% | −22% |
| hypergraph-kway | −1% | −15% | −28% |
| fixed-vertex | **−4%** | **−19%** | **−32%** |
| location-assign | +14% | +7% | −8% |

Win rate against KL across layers: `top-pair` 0 / 70 / 100% (N = 2 / 4 / 8), `fixed-vertex` 80 / 100 / 100%. The
40-layer top-pair sweep (`traffic_top_pair.csv` on the top-pair branch) gives the same picture.

| held-out, vs KL | N=2 | N=4 | N=8 |
|---|---|---|---|
| plain alltoall inter-node rows: top-pair / fixed-vertex / location-assign | −15 / −10 / −17% | −17 / −9 / −21% | −11 / −9 / −17% |
| busiest node's RBD inter-node rows: top-pair / fixed-vertex | −4 / −3% | −16 / −9% | −19 / −20% |
| GPU receive imbalance (max/mean): KL / top-pair / fixed-vertex | 1.75 / 1.25 / 1.53 | 1.95 / 1.44 / 2.05 | 2.23 / 2.29 / 2.36 |

Takeaways:
- **Top-pair helps, but it is not the best option.** It beats KL from N=4 up and is clearly better at N=8. At N=2 it is
  worse on total RBD traffic, because the greedy fills a node with whatever pairs come first and never revisits a choice.
- **Most of the gain at N > 2 comes from going k-way** (`hypergraph-kway`, which ignores location). The bisection
  baseline is weak at 4 and 8 nodes. Adding token location as fixed vertices removes a further **3–5%** of RBD traffic.
- **Co-activation and token location pull in different directions.** Location alone (`location-assign`) is the best
  choice for the plain alltoall but poor for RBD. `fixed-vertex` is the best for RBD, and top-pair sits between them.
- Held-out results are within 1–3 points of in-sample, so the placements generalize to later tokens of the same sequences.

## Real nodes (`run_placements.sh`, jobs 60286698 / 60286699)

Placements are fit on all tokens (as in the earlier runs) for layers 0 and 20. Each script run does 3 warmup and
5 timed iterations, and the script was run 3 times. The table shows mean ms, max across ranks, and the change vs KL.
Raw output is in `docs/partition/placements_N*.out` and `node_timings.csv`.

**RBD dispatch (stage 1 + stage 2):**

| placement | N=2 L0 | N=2 L20 | N=4 L0 | N=4 L20 |
|---|---|---|---|---|
| contiguous | 1.70 (+13%) | 1.71 (−8%) | 2.24 (+37%) | 2.96 (+51%) |
| kl-bisection | 1.50 | 1.87 | 1.63 | 1.96 |
| top-pair | 1.54 (+2%) | 1.72 (−8%) | 1.52 (−7%) | 1.66 (−15%) |
| hypergraph-kway | **1.41 (−6%)** | 1.85 (−1%) | **1.34 (−18%)** | 1.67 (−15%) |
| fixed-vertex | 1.42 (−5%) | 1.80 (−4%) | 1.38 (−16%) | **1.45 (−26%)** |
| location-assign | 1.63 (+8%) | **1.68 (−10%)** | 1.82 (+12%) | 1.77 (−10%) |

Std over the 3 runs is ≤ 0.09 ms, except a few outliers (contiguous N=4 L20 at 1.25 ms, fixed-vertex N=4 L0 at 0.17 ms, location-assign N=4 L20 at
0.22 ms). Plain-alltoall times are too noisy for conclusions (std up to 2 ms with 5 iterations). For the record,
`location-assign` is the fastest plain alltoall at N=4 (−10% / −37% vs KL).

Takeaways:
- At **4 nodes, fixed-vertex is 16–26% faster than KL on RBD and top-pair is 7–15% faster.** At 2 nodes everything is
  within about ±8%. That matches the offline model, where the gap grows with node count.
- **Offline traffic predicts stage-1 time well in 3 of the 4 configs.** Across placements, the correlation between total
  stage-1 inter-node MiB and measured stage-1 ms is 0.95 / 0.97 / 0.96 at N=2 L0, N=4 L0 and N=4 L20.
- **N=2 layer 20 is the exception (correlation −0.73), and contiguous is fastest there.** Every partition cuts only *one*
  direction. The other direction stays at ~64 MiB, which is the cap: all 16384 tokens on that node need the other node
  (fixed-vertex: node0→1 63.8, node1→0 26.7 MiB; contiguous: 63.7 / 63.4). The busiest GPU's inter-node send is also
  16.0 MiB in every placement, so no partition shortens the critical path. That explains *no gain*, but not why the
  partitions are *slower*: contiguous has the most per-GPU receive load. Partitions make per-GPU-pair message sizes much
  more uneven (coefficient of variation 0.22 contiguous vs 0.30–0.45). One possible cause is that NCCL handles this
  asymmetric pattern worse. **Not verified.**
- **N=2 has little headroom in general.** With top-8 of 256 experts, almost every token needs both halves (99.4%
  contiguous, 50% even after the earlier bisection). RBD stage 1 sends at most 1 row per token per remote node, so the
  only savings come from tokens that become fully local.

## Verdict and next step

The top-pair idea works directionally, and token location matters, especially for the plain alltoall. The better way to
encode location is **fixed terminal vertices in the hypergraph**. That gives the exact objective with no heuristics, and
it beats both top-pair and KL on traffic and on time at N ≥ 4.

The next lever is to **optimize the bottleneck instead of the sum**: the max per-direction and per-GPU inter-node load.
`refine()` already evaluates exact swap deltas, so it can track the max instead. Experts could also be assigned to GPUs
within a node by inter-node load rather than total load. Separately, it is worth a microbenchmark of NCCL alltoall on
symmetric vs skewed split patterns to explain the N=2 layer-20 result.

## Caveats
- One forward of one text (8 contiguous 4096-token chunks). The held-out split only shows generalization to *later
  tokens of the same sequences*, not to new batches.
- Node timings cover 2 layers and 3 runs of 5 iterations each. Payloads are random bf16, and only the dispatch is timed.
- `top-pair` choices: a pair with one expert already placed joins that expert's node when there is room, and pairs whose
  experts are both placed are skipped. Other tie-breaking rules were not tried.
- KaHyPar is not in the `spec-EP` env. It was installed with `pip install --target` into a scratch directory, with
  `KAHYPAR_INI=km1_kKaHyPar_sea20.ini` from the KaHyPar repo. It is only needed offline: the `--save` mode writes the
  slots, and `premptive_partition.py RUN_DIR LAYER SLOTS.npz` replays them on nodes.

**Branches:** `exp/top-pair-partition` (traffic model, top-pair, node launcher) and `exp/fixed-vertex-partition`
(built on it: hypergraph / location placements, this report). Reproduce the offline numbers with:
`PYTHONPATH=. python benchmark/all2all/fixed_vertex.py RUN_DIR OUT.csv`
