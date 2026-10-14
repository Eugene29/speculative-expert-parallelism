# Speculative EP: overnight results (2026-10-13)

Qwen3.6-35B-A3B (40 MoE layers, 256 experts, top-8, bf16), DeepSpeed AutoEP, Perlmutter A100 nodes
(4 GPUs/node). All numbers are inference only, with the profiler **off** (3 repeats, median), no LM
head in the forward workload. Raw outputs: `$PSCRATCH/spec_ep/results/<run>/`; summaries, merged
traces and analyses are copied to `results/` in this repo (gitignored).

Workloads (per rank, every rank on different data):

- `decode B`: greedy generation of 128 tokens for B chat prompts; tok/s excludes the prefill.
- `forward N`: teacher-forced passes over N = B × 512 corpus tokens per step (the shape of a training
  step's forward). Corpus: 4 domains (wiki, instructions, Python, 20 languages), `data/corpus.jsonl`.
- `iid` shards: every rank sees the same domain mix. `domain` shards: each rank sees mostly one domain.

## 1. Baselines: AutoEP on 1 and 2 nodes

Total tok/s over all GPUs (per GPU in parentheses).

| workload | 1 GPU, stock HF (80 GB) | 1 GPU, AutoEP no comm (80 GB) | 1 node, EP 4 | 2 nodes, EP 8 |
|---|---|---|---|---|
| decode 1 | **17.2** | 10.1 | 32.6 (8.2) | 58.0 (7.3) |
| decode 16 | **211** | 129 | 422 (106) | 686 (86) |
| forward 512 | 1,542 | 3,586 | 14,582 (3,646) | 5,814 (727) |
| forward 8192 | 12,828 | 12,013 | 38,185 (9,546) | **6,690 (836)** |

- Crossing nodes is catastrophic for the training-like workload: per-GPU throughput drops **11x**
  (9,546 → 836). In the 2-node forward profile the dispatch and combine all-to-alls take 8.9 s of
  9.9 s GPU time per step (90%); on one node they are 15%.
- Decode at small batch is latency-bound (≈120 ms/token under AutoEP, mostly CPU launch overhead).
  AutoEP's MoE layer itself is the main cost: even with no communication (`ep_size=1`) it decodes
  at 10.1 tok/s against 17.2 for the stock HF model on the same GPU. EP then costs another ~20%
  per GPU on one node and ~30% on two. For large forwards AutoEP and stock HF are close (12.0k vs
  12.8k tok/s); at 512 tokens AutoEP's grouped GEMM is 2.3x faster than HF's per-expert loop.
- Why inter-node is so slow (microbenchmark, `results/microbench_w8.json`): an all-to-all between two
  GPUs on different nodes peaks at **2.3 GiB/s**, versus 120 GiB/s within a node. That rate looks
  like NCCL's TCP socket transport rather than RDMA over Slingshot (NCCL_SOCKET_IFNAME=hsn, no OFI
  plugin loaded). **Check this before building on the absolute numbers**: with the libfabric
  plugin the inter-node gap would shrink by roughly an order of magnitude.

### Profiles with every GPU in one view

Each run has `trace_merged.json.gz`: one CPU row and one GPU row per rank, labelled
`rank r @ node:gpuN`, aligned on a barrier marker (cross-node alignment error ≈ 0.1 ms). Open at
<https://ui.perfetto.dev>. The profiled window is 8 decode tokens, or 8 (1 node) / 4 (2 nodes) forward
batches, thinned to stage ranges, kernels, memcpys, collectives and CPU ops ≥ 200 µs so
that 8 ranks stay loadable (6–12 MB). Stage tables across ranks are in each `summary.md`.

| | 1 node, EP 4 | 2 nodes, EP 8 |
|---|---|---|
| decode 1 | `results/decode_ep4_w4_b1/` | `results/decode_ep8_w8_b1/` |
| decode 16 | `results/decode_ep4_w4_b16/` | `results/decode_ep8_w8_b16/` |
| forward 8192 | `results/forward_ep4_w4_b16/` | `results/forward_ep8_w8_b16/` |

### Comparing with `test_qwen.py`

The "stock HF" column is the fair stand-in for `test_qwen.py`: the same unmodified HF model, but with
real weights, on one 80 GB GPU, with the same prompts, timing and token counts as the EP runs
(`bench_ep.py --ep-size 0`). `test_qwen.py` as written can't be compared directly: it uses random
weights (uniform routing), `device_map="auto"` (layers run one GPU at a time), and has no timer,
warmup or fixed token count. Compare per-GPU numbers for latency and totals for throughput; the
gap between the two single-GPU columns is AutoEP's implementation, not parallelism.

## 2. Is routing predictable early enough? (plan step 2)

From 262k tokens of routing traces (`results/forward_ep4_w4_b16/routing_analysis.md`):

| predictor of layer L's top-8 | recall@8 | @16 | @32 |
|---|---|---|---|
| layer L's router on layer L-1's MoE input (`prev-layer`, a full layer of lead time) | 0.80 | 0.95 | 0.98 |
| layer L's router on its pre-attention input (`pre-attention`, one attention of lead time) | 0.82 | 0.95 | 0.98 |
| learned MLP 2048-1024-256 on the pre-attention input (held-out rank) | 0.77–0.80 | 0.92–0.94 | 0.97–0.98 |
| linear probe on the same input | 0.69–0.72 | 0.85–0.88 | 0.93–0.95 |
| the layer's 8 most popular experts (no input) | 0.13 | 0.21 | 0.34 |
| the previous token's experts | 0.42 | – | – |

- Reusing the next layer's router one layer early is already very good (≈0.72 in the first third
  of the layers, ≈0.84–0.87 in the rest, at P=8); a trained predictor did *not* beat it with this amount of data
  (`results/forward_ep4_w4_b16/predictor.json`). Initialising the predictor from the router weights
  is the obvious next try.
- Popularity is skewed but not extreme: the 64 most used experts of a layer take 54% of the
  assignments; the busiest expert gets 6.8x the mean load. Domains use different experts (overlap of
  their top-32 sets: 5–29%).

## 3. What caching remote experts buys (plan step 3)

### Moving experts versus moving tokens (microbenchmark)

| path | bandwidth | one expert (6.3 MB) |
|---|---|---|
| host pinned → GPU | 25 GiB/s | 0.25 ms |
| host pageable → GPU | 14–16 GiB/s | 0.36 ms |
| GPU → GPU, same node | 86 GiB/s | 0.10 ms |
| all-to-all, intra-node pair / inter-node pair | 120 / 2.3 GiB/s | |

A copy on a side stream did not slow concurrent GEMMs (5.40 → 5.42 ms), so expert fetches are
overlappable. Break-even: a fetched expert pays for itself (even with zero overlap) once it saves
about 6.3 MB × 2.3/25 ÷ 8 KB ≈ **72 inter-node token round trips**. Within a node it essentially
never does.

### Prototype (`src/specep/spec_layer.py`)

Each rank keeps its home experts plus `c` cache slots per layer holding replicas of remote experts;
assignments to a cached expert are computed locally, the rest take the normal AutoEP all-to-all.
Outputs match plain AutoEP exactly (max |diff| 0.0000 checked on every run). Two policies:

- `static`: the `c` most popular non-home experts, loaded once.
- `speculative`: before layer L, layer L's router is applied to layer L-1's MoE input; experts
  predicted to be used that are not cached are copied in from a pinned host pool on a side stream,
  replacing the weakest cached ones only if the swap wins by ≥1.5x **and** ≥72 assignments.

2 nodes, EP 8, forward, tok/s total (speedup over plain AutoEP):

| shards, tokens/rank/step | no cache | static 32 | speculative 32 | static 64 |
|---|---|---|---|---|
| iid, 512 | 5,814 | 8,016 (1.38x) | 8,182 (1.41x) | 10,065 (1.73x) |
| iid, 8192 | 6,690 | 10,239 (1.53x) | 10,467 (1.56x) | 14,485 (**2.17x**) |
| domain, 512 | 5,715 | 7,812 (1.37x) | 8,054 (1.41x) | – |
| domain, 8192 | 6,690\* | 9,667 (1.44x) | **11,662 (1.74x)** | – |

\* the 2-node domain-shard 8192 baseline did not finish before the allocation ended; the iid
baseline is used (remote share is the same, 87.4%).

- Replicating remote experts helps a lot across nodes: 64 extra experts per layer per GPU
  (+16 GiB) more than doubles throughput.
- Speculation beats static replication when ranks' data differ (domain shards: +21% over static
  at the same memory), and roughly ties when they don't. That matches the simulation below.
- Without the gain threshold, speculation lost to static (iid 512: 1.19x vs 1.38x): it swapped
  ~10 experts per layer per step, and those copies cost more than the token traffic they saved.
  The threshold cut swaps to 1.3 (512 tokens) and 3.3 (8192 tokens) per layer per step on iid
  shards, and 0.3 / 1.1 on domain shards.
- On one node, and for decode, the cache does **not** pay: intra-node all-to-all is cheap and the
  extra routing work costs 5–25% (`forward 512`: 0.76x; decode: 0.86–0.95x). A collective
  still runs for every layer even when nothing is remote, so a small-batch decode can't gain.

### Simulation (`routing_analysis.md`, 8 ranks on 2 nodes, 32 slots)

Share of assignments leaving the rank (`remote`) / leaving the node (`inter-node`), and experts
loaded per rank per layer per step:

| policy | iid 4096 tok: remote / inter-node / swaps | domain 4096 tok: remote / inter-node / swaps |
|---|---|---|
| none | 0.875 / 0.500 / 0 | 0.874 / 0.500 / 0 |
| static | 0.553 / 0.307 / 0 | 0.560 / 0.312 / 0 |
| speculative (prev-layer, cost-aware) | 0.524 / 0.231 / 7.3 | 0.426 / 0.183 / 3.7 |
| oracle (true counts) | 0.508 / 0.214 / 13.2 | 0.410 / 0.169 / 7.5 |

The predictor is within 1–2 points of the oracle everywhere, so the limit is cache size and swap
cost, not prediction quality.

### Placement (load balance and Azad's clustering idea)

| ranks | load max/mean, contiguous → popularity-balanced | ranks a token's 8 experts span: contiguous → co-activation clustered |
|---|---|---|
| 4 | 1.13 → 1.02 | 3.61 → 2.64 |
| 8 | 1.24 → 1.03 | 5.27 → 3.54 |

A greedy reshuffle by popularity nearly removes AutoEP's load imbalance. Clustering experts that
fire together cuts the destination ranks per token by a third, which matters for token-major
dispatch (DeepEP-style, one copy per destination rank), not for AutoEP's per-assignment all-to-all.

## 4. Caveats and what I'd do next

- **Training framing.** In training a replica needs its gradient reduced with the home copy and
  its weights refreshed after each optimizer step. Per step that costs roughly one fetch per
  replica, i.e. the `swaps` column for the speculative policy, or `slots` for static. The swap
  counts here are therefore the right currency, but optimizer-state memory will shrink the slots
  available.
- **The inter-node transport.** Verify whether NCCL can use the Slingshot OFI plugin. If inter-node
  all-to-all becomes ~10x faster, the break-even rises from ~72 to ~700 saved assignments per swap,
  and only static replicas or large/skewed batches will pay.
- **Cheaper fetches.** Fetching from a peer GPU on the same node (86 GiB/s, ~3.5x host) is the
  obvious next prototype: it is the plan's "global level, keep one non-evictable copy" design.
- **Prototype overhead.** On one node the extra partitioning costs ~1 ms per layer at 512 tokens;
  fusing it into the router would recover the 1-node losses.
- **Scale.** Only 1 and 2 nodes were tested; data is 768 documents. The trends (remote share
  ≈ 1 − 1/ranks, inter-node share ≈ 1 − 1/nodes) should grow with node count.

## Reproducing

```bash
python scripts/prepare_data.py                       # data/, login node
SLURM_JOB_ID=<job> scripts/slurm/launch.sh 2 4 scripts/bench_ep.py --model-path <model> \
    --ep-config configs/qwen_ep.json --ep-size 8 --workloads decode:1 forward:16 \
    [--record-routing] [--cache-slots 32 --cache-policy speculative --cache-min-gain 72 \
     --cache-popularity <run>/expert_popularity.npy]
python scripts/summarize_run.py <results>/<run>      # stage table + merged trace
python scripts/analyze_routing.py <results>/forward_ep4_w4_b16
python scripts/train_predictor.py <results>/forward_ep4_w4_b16
PYTHONPATH=src:scripts python scripts/collect_results.py <results>   # all runs in one table
SLURM_JOB_ID=<job> scripts/slurm/launch.sh 2 4 scripts/microbench_comm.py
```
