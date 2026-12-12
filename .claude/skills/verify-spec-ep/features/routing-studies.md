# Routing studies

CPU reports that read recorded routing and print a table. They need no GPU, so they
run whatever doctor says about GPU memory. `benchmark.summarize` turns layer benchmark
outputs into one Markdown table.

## Sub-features

- `study-guests` (`benchmark.guest_choice`): copies and pilots left per guest rule and slot count.
- `study-hot` (`benchmark.hot_experts`): how much load the hottest experts carry and how stable they are.
- `study-prefetch` (`benchmark.prefetch_bound`): per-layer bound for swaps and guests.
- `study-plan` (`benchmark.plan_cost`): time of the RBD plan kernels on synthetic routing. This one uses the GPU.
- `study-summarize` (`benchmark.summarize`): a table from `*.out` files of layer drives.

## How to get to it (user POV)

- Run `python -m benchmark.<name> RUN_DIR ...` from the repo root with the repo on `PYTHONPATH`.

## Driving it with verify.sh

Preconditions: the baseline of [README.md](./README.md). For `summarize`, `layer.out`
and `replicas.out` of this run.

- **Guest choice.** Run `$V run guest_choice $PY -m benchmark.guest_choice $R --experts 256 --nodes 2 --slots 4 8`.
  The output starts `2 nodes x 4 ranks, 256 experts, 40 layers, 4096 tokens per rank, top 8`
  and has a row `| redundant | pilots | 4 | 79.0% | 97.4% | 1.008x | 11 |`.
- **Hot experts.** Run `$V run hot_experts $PY -m benchmark.hot_experts $R --hot 16 64`.
  The row for 16 reads `16   6.2%   19.4%     20.6%   32.4%     0.28    9.5`.
- **Prefetch bound.** Run `$V run prefetch_bound $PY -m benchmark.prefetch_bound $R --experts 256 --nodes 2 --layers 0 --device cpu`.
  The layer 0 row starts `| 0 | 0.997 | 56 | 75.4% | 98.8% |`.
- **Plan cost.** Run `$V run plan_cost $PY -m benchmark.plan_cost --world 4`. Two lines
  start `kernel plan, world 4, E 512, k 10, 4096 tokens, lanes 1:` and `lanes 2:`, each
  with `40960 stage 1 rows`.
- **Summarize.** Run `$V run summarize $PY -m benchmark.summarize $E/layer.out $E/replicas.out --by file`.
  The table has a `layer` row with `131353 | 32663` and a `replicas` row with `103841 | 29064`.

## Gotchas

- The quoted table values are deterministic for this recording. A change in them is a
  change in the routing math, which is what these drives exist to catch.
- `plan_cost` prints microseconds from a shared GPU. Only the row counts are proof.
- `guest_choice` and `prefetch_bound` read all 40 layers unless told otherwise and take
  up to a minute.
