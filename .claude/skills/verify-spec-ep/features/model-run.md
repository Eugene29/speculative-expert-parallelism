# Model run

`scripts/ds_moe.py` loads a Qwen MoE under DeepSpeed AutoEP, installs a mode on every
MoE layer, compares each mode's logits with the first mode's, and times forwards.

## Sub-features

- `model-modes` runs `--modes`; the first one is the reference for the logits.
- `model-logits` prints, per mode, the largest logit difference and the share of equal top tokens.
- `model-guests` runs `rbd_guests:slots=N`, which borrows experts one layer ahead.
- `model-record` saves every rank's routing with `--record`.
- `model-profile` writes event files with `--profile events`.

## How to get to it (user POV)

- On the cluster: `scripts/run_ds.sh` under `srun`, on the full checkpoint in bfloat16.
- On the login node: `LOGS=DIR python scripts/login_dry_run.py scripts/ds_moe.py --model TINY ...`.

## Driving it with verify.sh

Preconditions: the baseline of [README.md](./README.md), plus `$V doctor` reports
`ok` for 8 GiB of free GPU memory and for the tiny checkpoint
`/pscratch/sd/e/eku/spec_ep/models/tiny_qwen`.

- **Default modes.** Run `$V model` (`autoep rbd two_lane`, float32, `--seq-len 512`).
  `model.out` has one line per mode of the form
  `<mode>: first forward <s> s | last logits differ from autoep by up to <e> (relative), same top token on 100.0% of the last tokens | peak GPU memory ...`,
  a table of `| moe | autoep/... |` event rows, and ends with four
  `rank r: peak allocated 1.55 GiB, peak reserved 1.82 GiB` lines. `$E/model/events/` exists.
- **Guests and recording.** Run `$V model guests --record --modes autoep rbd_guests:slots=4`.
  `guests.out` has the logits line for `rbd_guests:slots=4`, and `$E/guests/` holds
  `experts_rank0..3.pt` and `history_rank0..3.pt`.

## Gotchas

- The four ranks reserve about 7.3 GiB together. With less free, the second mode's
  first forward dies with `torch.OutOfMemoryError` and the other ranks print
  `Connection closed by peer`. This happened on 2026-12-11 with 4.9 GiB free: report
  the drive as blocked, and rerun when doctor passes.
- The first mode's first forward takes over a minute while Triton compiles.
- The `--record` files can exist after a failed drive. They do not prove the mode ran; the logits line does.
- `two_lane_placed` needs a `--placements` file from `benchmark.prefetch_bound`. It is not driven here.
- float32 on a tiny checkpoint proves the wiring. bfloat16 and the full model run only on the cluster.
