# Experiments 1 & 2 (2026-10-15)

Model: Qwen3.6-35B-A3B (bf16, 40 layers, 256 experts, top-8), DeepSpeed AutoEP, A100-40GB (Perlmutter).
Interactive allocations 59838062 (1 node) and 59838063 (2 nodes). Logs: `logs/exp1_<job>_N<n>_c<compile>_s<seq>/`, `logs/int_exp1_N1.out`.

## 1. Throughput (TFLOPS/GPU)

FLOPs are counted analytically (`analytic_fwd_flops` in `scripts/ds_moe.py`): 2 x params x tokens for every
linear layer, counting only the top-8 active experts, plus causal full-attention (2·T²·H·d) and a
linear-attention estimate. Per 4096-token sequence: **25.8 TFLOPs** (dense incl. lm_head 15.9, experts 8.3,
full-attn 1.4, linear-attn 0.3). Time = median of 5 synced forwards, max over ranks. Each rank runs its own sequence.

| tokens/GPU | 1 node EP4 eager | 1 node EP4 compiled | 2 nodes EP8 eager | 2 nodes EP8 compiled |
|---|---|---|---|---|
| 4096 | 62.7 (411 ms) | **81.1** (318 ms) | 33.2 (777 ms) | 38.2 (675 ms) |
| 1024 | 39.1 (158 ms) | 56.2 (110 ms) | 26.6 (233 ms) | 29.8 (207 ms) |

- The old profiler number (16 TFLOPs/rank) was an undercount; the true work is 25.8 TFLOPs/rank/forward.
  Utilization is still low: best case is 26% of A100 bf16 peak (312).
- Going 1 → 2 nodes at the same per-GPU work roughly halves throughput (81 → 38 compiled), and compile gains
  shrink (+29% → +15%): the inter-node all-to-all dominates. This supports the project's premise.

## 2. Expert prediction from earlier layers

`scripts/predict_acc.py`, 8 sequences x 4096 tokens from `data/long_text.txt`, layers 1–39 (layer 0 has no predecessor).

- **A**: gate_L(ln_L(output of layer L-1)) — available before attention L.
- **B**: gate_L(router input of layer L-1) — available before layer L-1's experts (more lead time).
- **C**: gate_L(ln_L(output of layer L-2)) — two layers of lead time.

| metric | A | B | C |
|---|---|---|---|
| token recall@8 (top-8 predicted vs true top-8) | **0.816** | 0.782 | 0.729 |
| token recall@16 | 0.950 | 0.930 | 0.887 |
| token recall@32 | 0.984 | 0.974 | 0.950 |
| exact top-8 set match | 0.192 | 0.133 | 0.079 |
| assignment coverage, 8-token group | 0.911 | 0.887 | 0.865 |
| assignment coverage, 64-token group | 0.971 | 0.959 | 0.954 |
| assignment coverage, 512-token group | 0.996 | 0.993 | 0.993 |
| #true experts used, 64 / 512 / 4096 tokens | 99.5 / 190.8 / 245.9 | | |

"Assignment coverage" = fraction of token→expert assignments whose expert is in the union of the group's
predicted top-8 (what matters for a prefetch cache shared by a group of tokens).

Per-layer recall@8 (A): weakest at the first layers (L1–2: 0.59) and last layers (L36–39: ~0.78);
0.82–0.89 in the middle.

Takeaways:
- Router-on-previous-layer predicts ~82% of a token's experts; widening to top-16 catches 95%.
- For groups of tokens prediction gets much better (97% at 64 tokens), but the group also needs many
  experts: 64 tokens already touch ~100 of 256 experts per layer, 4096 tokens touch ~246. So prediction
  can cut expert traffic only at small token counts (decode / small micro-batches); at large prefill
  almost every expert is needed anyway.
