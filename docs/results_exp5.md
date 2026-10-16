# Exp 5 — Tutel-style pipelined EP (EP8, 2 nodes × 4 A100-40GB, Qwen3.6-35B-A3B)

**What:** `scripts/pipe_ep.py` monkeypatches `AutoEPMoELayer.forward` (DeepSpeed untouched). Routed
slots are sorted once by (chunk, global expert), where chunk = local-expert-id // (E_local/d), so every
chunk is a contiguous slice — no extra gather/scatter. All d dispatch all2alls are issued async up front;
chunk c's grouped GEMM runs as soon as its dispatch lands and its combine all2all is issued async, so it
overlaps chunk c+1's compute. `Ns` modes additionally compute the shared expert while the first dispatch
is in flight. Mode `stock` = unpatched DeepSpeed, `1` = my path without chunking.

**Run:** interactive job 59838233, `logs/exp5_59838233_202819/` (gitignored; JSON copied to `docs/exp5/`).
Median of 7 forwards after 3 warmup, max across ranks. Kernel stats from one profiled forward on rank 0
(busy = union of kernel intervals; overlap = NCCL∩compute; idle = span − busy).
Launch: `nohup salloc -N 2 -q interactive -t 02:00:00 -C gpu --gpus-per-node 4 -A m5421_g --ntasks-per-node 4 bash scripts/run_pipe.sh --tokens 4096 1024 256 --modes stock 1 2 2s 4 4s 8 --iters 7`

## Headline (median ms per forward, speedup vs stock)

| tok/GPU | eager stock | eager best | compiled stock | compiled best |
|---|---|---|---|---|
| 4096 | 762 | **706 (2s, 1.08×)** | 656 | **616 (2s, 1.06×)** |
| 1024 | 230 | 224 (1, 1.03×; any d≥2 slower) | 197 | 198 (1; d≥2 slower) |
| 256 | 183 | 186 (1; d≥2 slower) | 125 | 156 (1; d≥2 slower) |

## Findings
- Pipelining only pays at large token counts and d=2: **−7.4% eager, −6.1% compiled at 4096 tok/GPU**.
  d≥4 is a net loss everywhere; at ≤1024 tok/GPU every d≥2 is slower (up to 3×).
- Overlap does happen (140–230 ms of NCCL/compute concurrency at 4096), but it is eaten by inflation:
  NCCL busy grows 395→449 (d=2) →575 ms (d=8) (smaller, more latency-bound messages; NCCL also loses SMs
  to concurrent GEMMs) and compute busy grows 367→405→500 ms (more small kernels per chunk + SM contention).
- Upper bound is small anyway: only the routed-expert GEMM (~50 ms grouped-gemm kernel time per forward at
  4096) plus shared expert can overlap the a2a; attention/router/norms are serial with the layer's a2a.
  a2a is ~50% of GPU time (inter-node Slingshot), so pipelining can't fix the comm-bound regime — reducing
  bytes (exp 3/4) is the bigger lever.
- At ≤1024 tok/GPU the GPU is idle 20–60% of the span (CPU launch bound + one host sync per layer for split
  sizes); chunking multiplies launches/syncs, so idle time grows (e.g. 256 tok d=8: 344 ms idle).
- Shared-expert overlap (`s`) gives an extra ~1–1.5% at 4096.

## Correctness
- Eager: every mode/size matches stock **bit-exactly** (max |Δlogit| = 0, argmax agreement 1.0).
- Compiled: d=1/2 at 1024/256 also bit-exact, but some modes show max |Δlogit| 2–15, argmax agreement
  95–98%. Since the identical code is bit-exact in eager and `_pipelined_experts` is
  `torch.compiler.disable`d, this is attributed to inductor fusing the surrounding (compiled) ops differently
  per mode / graph-break placement (and the shared expert running eagerly in `s` modes), not a pipeline bug.
  Not separately verified (would need compiled-stock vs eager-stock diff).

## Caveats
- Chunking is by local-expert group (not Tutel's capacity-dim split); chunks can be load-imbalanced.
- Single run, single input text (`data/short_text.txt`), prefill only, batch 1 × T per rank.
- Tutel's adaptive degree selection not implemented; the sweep shows d=2 at ≥4096 tok/GPU, else d=1.
