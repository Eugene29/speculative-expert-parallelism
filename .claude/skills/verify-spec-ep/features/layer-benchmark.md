# Layer benchmark

`benchmark.all2all.combine_dispatch` replays one layer of recorded routing with random
tokens, checks every mode's combined output against plain, then times each mode.

## Sub-features

- `layer-modes` runs the modes named by `--modes`; plain always runs.
- `layer-check` prints one `checking <mode> against plain` line per mode and fails above `2e-2`.
- `layer-rows` prints the inter-node rows of plain and rbd.
- `layer-settings` takes a mode as `name:key=value,...` and a pilot rule with `--pilot`.
- `layer-expert` times communication only (`--expert identity`) or with a feed-forward block (`--expert ffn`).

## How to get to it (user POV)

- On the cluster: `scripts/run_benchmark.sh` under `srun`, one process per GPU.
- On the login node: `python scripts/login_dry_run.py benchmark.all2all.combine_dispatch RUN_DIR LAYER ...`.

## Driving it with verify.sh

Preconditions: the baseline of [README.md](./README.md).

- **Default modes.** Run `$V layer`. `layer.out` starts with
  `2 nodes x 2 GPUs: fake0, fake1 | layer 0 | E=256 H=256 k=8 | 8192 tokens per rank | expert identity`,
  then `inter-node rows per direction: plain 131353 (50.1% of copies), rbd 32663 (4.02x fewer)`,
  then a `checking ... max relative error 9.17e-03` line for each of `plain_fused`, `rbd`
  and `two_lane`, then `2 rounds x 1 timed calls per mode:` and one `median` line per mode.
- **Settings.** Run `$V layer settings --modes plain two_lane two_lane:early=0.5 --pilot first`.
  A `checking` line and a timing line appear for `two_lane` and for `two_lane:early=0.5`.
- **Real experts.** Run `$V layer ffn --expert ffn --modes plain rbd`. The header ends in
  `expert ffn`.
- **Another layer.** `$V layer` fixes layer 0. For another, use
  `$V run layer4 $PY scripts/login_dry_run.py benchmark.all2all.combine_dispatch $R 4 --hidden 256 --gpus-per-node 2 --repeats 2 --modes plain rbd`.

## Gotchas

- The row counts and the `9.17e-03` error are deterministic for this recording, layer 0,
  `--hidden 256` and 4 ranks. A different number means the routing or the math changed.
  The error is that large because tokens are bfloat16.
- `rbd` and `two_lane` need two nodes. The dry run fakes them; `--gpus-per-node` must
  stay `2` to match it.
- `deepep`, `tutel` and the other baselines need NCCL or their own builds. They are
  not driven here.
- A crashed rank shows on the others as `Connection closed by peer`. The cause is the
  first traceback in `NAME.out`, not the last.
