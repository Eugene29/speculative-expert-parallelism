# Exp 3 / 4 — speculative just-in-time expert loading (2026-10-15)

Branch `exp/jit-experts`. Code: `src/jitep/moe.py`, `scripts/bench_jit.py`,
`scripts/ds_baseline.py`, `scripts/run_jit.sh`. Raw data: `logs/jit_59838246/results.jsonl`
(salloc job 59838246, interactive QOS, 2 nodes × 4 A100-40GB, Qwen3.6-35B-A3B bf16, eager).

## Setup

- **Ownership:** EP8 layout. Rank r owns experts [32r, 32r+32). Its *mirror* experts are the ones
  owned by its peer on the other node (r^4).
- **Dispatch:** tokens go only to GPUs inside their own node, over a 4-rank all-to-all. Expert e
  goes to local GPU (e % 128) // 32, which holds e either as an owned expert or as a mirror.
- **Mirror slots:** each GPU has two layers of mirror slots (2 × 32 experts, ~400 MB). Mirrors are
  *not* kept resident.
- **Predictor:** layer L's router, including L's post-attention RMSNorm, applied to a residual state
  of layer L-1. The node-level union of predicted top-8 is prefetched on a side stream.
  - `mid`: the post-attention residual of L-1. Prefetch overlaps MoE L-1 + attention L.
  - `out`: the output of L-1. Prefetch overlaps attention L only.
  - Layer 0 is always a miss.
- **Misses:** a needed mirror that wasn't prefetched is loaded synchronously.
- **Modes:**
  - `a2a`: my EP8 token all-to-all baseline, using the same grouped-GEMM expert kernel.
  - `resident`: upper bound. EP4 per node, all experts on GPU, DP=2.
  - `cpu` (exp 3): JIT copy from pinned host memory. No inter-node communication at all.
  - `remote` (exp 4): JIT copy of weights from the peer GPU over NCCL p2p. Prefetches and misses
    use separate communicators.
  - `deepspeed_*`: stock AutoEP EP8, eager and `engine.compile()`.
- **Inputs:** a different slice of `data/long_text.txt` per rank. Latency is the median of 5
  forwards (max over ranks) after 2 warmups, and includes lm_head over all positions.

## Results (per forward)

Latency in ms. **Bold** = fastest non-upper-bound row for each T.

| tokens/GPU | DS eager | DS compiled | a2a (ours) | **cpu:mid** | cpu:out | remote:mid | remote:out | resident (UB) |
|---|---|---|---|---|---|---|---|---|
| 4096 | 765 | 650 | 786 | **572** | 665 | 651 | 913 | 484 |
| 512  | 164 | **135** | 196 | 460 | 448 | 468 | 645 | 187 |
| 64   | 156 | **112** | 155 | 386 | 348 | 361 | 509 | 165 |
| 8    | 156 | **109** | 144 | 287 | 245 | 305 | 355 | 151 |
| 1    | –   | –   | 131 | 174 | 170 | 230 | 229 | 133 |

Prediction quality and traffic. Hit rate = fraction of the node's needed mirror experts that were
prefetched. Precision = fraction of prefetched experts actually used. GB moved is weights, summed
over 8 GPUs, per forward.

| tokens/GPU | hit mid / out | precision mid / out | missed experts (mid) | weight GB moved | a2a inter-node token GB | peak GiB jit / resident / a2a |
|---|---|---|---|---|---|---|
| 4096 | 0.974 / 0.974 | 0.999 / 0.999 | 267 (all layer 0) | 64.4 | 43.0 | 17.9 / 25.4 / 17.8 |
| 512  | 0.949 / 0.957 | 0.962 / 0.957 | 464 | 59.8 | 5.37 | 14.6 / 22.1 / 14.5 |
| 64   | 0.899 / 0.924 | 0.891 / 0.884 | 597 | 41.4 | 0.68 | 14.1 / 21.6 / 14.1 |
| 8    | 0.855 / 0.875 | 0.872 / 0.883 | 464 | 22.6 | 0.084 | 14.1 / 21.6 / 14.0 |
| 1    | 0.740 / 0.766 | 0.798 / 0.819 | 140 | 4.0 | 0.010 | 14.1 / 21.6 / 14.0 |

## Takeaways

1. **Prefill (4096 tokens/GPU): JIT from CPU (exp 3) is the fastest real option.**
   - 572 ms, vs 786 for our a2a, 765 for DS eager and 650 for DS compiled (compiled isn't apples to
     apples; ours is eager).
   - That is 1.37× faster than our a2a, and 1.18× slower than the fully resident upper bound.
   - It uses 7.5 GiB/GPU less memory than resident.
   - Almost every expert is needed at this batch size: 16k tokens per node × 8. So this works as
     "stream the other node's half of each layer from host RAM, one layer ahead". The predictor
     barely matters here.
   - At 8 GB/GPU per forward, the effective H2D rate is about 14 GB/s, overlapped with compute.
2. **Small batches (≤512 tokens/GPU): weight-moving loses badly.**
   - It is 1.3–2.6× slower than a2a.
   - Moving an expert costs 6.3 MB of weights. Moving a token costs 4 KB per expert hop.
   - At T=8, the node union of predicted experts still covers about 30% of all mirrors, so each GPU
     moves about 2.8 GB per forward, against 10 MB of tokens for a2a.
   - At these sizes inter-node a2a is cheap anyway: a2a ≈ resident. The fixed per-forward cost is
     about 130 ms, mostly launches and host syncs, not communication.
3. **Remote weights (exp 4) are slower than host RAM (exp 3) in every case.**
   - Slingshot p2p for weights loses to local PCIe.
   - Misses are also more expensive, because they need a paired NCCL handshake: about 2–5× the miss
     time of the CPU path.
4. **`mid` vs `out` trade-off.**
   - `out` predicts slightly better (+1–3 pts hit rate at small T).
   - `mid` gives more overlap. With large transfers `mid` wins: 572 vs 665 ms for cpu at 4096, and
     651 vs 913 for remote.
   - With small transfers the better prediction of `out` wins: 245 vs 287 ms for cpu at T=8.
5. **Prediction accuracy (node-level set recall) falls as the batch shrinks.** It goes from 0.97
   at 4096 to 0.95 at 512, 0.90 at 64, 0.86 at 8 and 0.74 at 1 (all `mid`). With few tokens the
   predicted union is small, so each wrong per-token guess counts for more.

## Correctness

- **Layer check against HF:** layer 3's MoE output on rank 0 matches the original HF
  `Qwen3_5MoeSparseMoeBlock` in every mode. Relative max error is ≤ 4.4e-3 at T=4096 and ≤ 7e-4
  at smaller T, which is bf16 level.
- **All 40 layers** (debug run, salloc 59838176, `DEBUG_LAYERS=1`): a2a vs resident on identical
  inputs differ by ≤ 1.6e-2 absolute in the last layer and ≤ 1e-3 in most layers.
- **Nondeterminism exists in every mode.** Both a2a and resident are nondeterministic at 1-ULP
  level from run to run (fp32 atomic `index_add_`).
- **End to end:** argmax agreement with a2a is 0.94–0.97 for every non-a2a mode, including
  resident, which loads nothing. Rerunning the *same* mode agrees only 0.94–1.0. So the end-to-end
  differences are bf16 noise amplified over 40 layers, not prediction or loading errors. Wrong
  predictions don't affect correctness, because misses are always loaded before use.

## Caveats

- All of our modes are eager with host syncs every layer: the routing counts and the prefetch and
  miss masks. Nothing is CUDA-graphed. DS compiled shows that about 25–45 ms of the small-T
  overhead can be compiled away, which would make the weight-moving gaps look relatively worse.
- Layer 0 is never predicted. At 4096 tokens that accounts for all 267 misses (32 mirrors × 8
  GPUs, plus some).
- There is no cross-layer cache or eviction. Mirrors are re-fetched every forward. A cache of
  frequently used experts would help small-T decoding, but with 256 experts × 40 layers and low
  reuse per step, its value is limited. Not tested.
- These are single-forward prefill latencies, not a decode loop with a KV cache (`use_cache=False`).
  T=1 and T=8 are proxies for decode-sized batches.
- Peak memory for the JIT modes is dominated by owned experts (8 GB), dense weights (4.9 GB) and
  activations. Their savings vs resident (7.5 GiB/GPU) is exactly the mirror half.
