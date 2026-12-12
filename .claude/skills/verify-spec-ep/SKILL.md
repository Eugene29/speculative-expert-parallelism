---
name: verify-spec-ep
description: Drive spec-EP (speculative expert parallelism, the MoE dispatch-and-combine benchmarks in this repo) through its command-line surface on a Perlmutter login node and capture proof. Use it to show that a change to spec_ep/, benchmark/ or scripts/ still runs and that every dispatch mode still gives plain's answer, before spending GPU node-hours.
---

# Verify spec-EP

spec-EP has no server and no UI. A user touches it through commands: the layer
benchmark `python -m benchmark.all2all.combine_dispatch`, the model run
`scripts/ds_moe.py`, the CPU reports under `benchmark/`, and `pytest`. On the cluster
these run under `srun`, one process per GPU. This skill drives the same commands on
the login node, where `scripts/login_dry_run.py` starts 4 processes that share the one
login GPU, talk over gloo, and pretend to be 2 nodes of 2 GPUs.

What the login node proves: the code runs, and every mode's output matches plain.
What it cannot prove: any timing, NCCL behavior, or anything about real inter-node
links. Timings printed here mean nothing. Never report them as results.

Read `features/README.md` next, then the feature file for what you changed. The map
lists every drive with the lines that prove it. `docs/architecture/` explains the code.

## Helper

`.claude/skills/verify-spec-ep/verify.sh` runs every drive below with a time limit and
writes its proof. Set `RUN_ID` once so all drives of one verification share a folder.

```bash
export RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)
V=.claude/skills/verify-spec-ep/verify.sh
$V doctor                      # read-only: is this checkout and node worth driving?
$V tests                       # pytest smoke test (tests/test_rbd.py -m smoke), on the GPU
$V tests tests/                # the full suite, only before a commit
$V layer                       # layer benchmark, 4 fake ranks, default modes
$V layer NAME ARGS...          # same with your own combine_dispatch arguments
$V counts                      # benchmark.replica_count on the recorded routing, CPU
$V model                       # scripts/ds_moe.py on the tiny checkpoint, 4 fake ranks
$V run NAME COMMAND...         # any other command, with the same proof files
$V cleanup                     # kill what this run started, keep the proof
```

Every drive exits with the command's exit code and prints the last 25 lines of output
(`TAIL=80` for more).

## Launch

There is nothing to keep alive. Each drive is a fresh set of processes that exits.

- Run from the repo root on a login node, outside any SLURM job.
- Python is `/global/cfs/cdirs/m5421/eku/envs/spec-EP/bin/python`. The helper calls it
  by path; no `conda activate` is needed. `spec_ep` is an editable install of this checkout.
- The helper sets `PYTHONPATH` to the repo root, `TRITON_CACHE_DIR=/tmp/triton_$USER`
  (a Triton cache on Lustre has hung ranks) and `USE_NVRTC=1`.
- Inputs that must already exist: the recorded routing
  `logs/2026_oct/2026-10-16_14-07-50/experts_rank{0..7}.pt` and, for the model drive
  only, the tiny checkpoint `/pscratch/sd/e/eku/spec_ep/models/tiny_qwen`. Neither is
  in git. If one is missing, report it; do not substitute random routing.
- Ready means the drive printed its header line. For `layer` that is
  `2 nodes x 2 GPUs: fake0, fake1 | layer 0 | ...`, about 10 seconds in.

## Doctor

`$V doctor` changes nothing. It prints the commit and the count of uncommitted files,
then one `ok` or `FAIL` line per check: on a login node, env Python present, `spec_ep`
resolves to this checkout's `spec_ep/rbd.py`, one CUDA GPU visible, 8 GiB of GPU memory
free, the recorded routing and the tiny checkpoint present, no drive of this run still
alive. It exits non-zero on any `FAIL`. Run it first, and again whenever a drive hangs
or dies with an out-of-memory error.

A `FAIL` on the tiny checkpoint blocks only the model drive. A `FAIL` on free GPU
memory blocks the model drive (4 ranks reserve about 7.3 GiB; it died out of memory
with 4.9 GiB free on 2026-12-11). The layer drives and the smoke test passed with
4.9 GiB free, and the CPU reports need none.

## Drive

The stable handles are command-line flags and the lines the commands print.

- **Layer benchmark.** `$V layer` runs
  `scripts/login_dry_run.py benchmark.all2all.combine_dispatch <recording> 0 --hidden 256 --gpus-per-node 2 --repeats 2 --modes plain plain_fused rbd two_lane`.
  Pass your own flags after an optional name: `$V layer replicas --replicas pilots --budget 16 --cover --modes plain rbd`.
  Keep `--hidden 256`: other users hold most of the login GPU's memory.
- **Model.** `$V model` runs `scripts/ds_moe.py` through the same dry run on the tiny
  checkpoint in float32, with `--modes autoep rbd two_lane`.
- **CPU reports.** `$V counts` needs no GPU.
- **Tests.** `$V tests` puts one process per rank on the login GPU.
- **Anything else.** `$V run NAME COMMAND...`, for example
  `$V run trace_report /global/cfs/cdirs/m5421/eku/envs/spec-EP/bin/python -m benchmark.trace_report logs/verify/$RUN_ID/traces`.

Arguments of `login_dry_run.py` itself (`--ranks`, `--fake-gpus-per-node`) go before
the target; the target's own `--gpus-per-node` must match `--fake-gpus-per-node`.

## Evidence

Proof goes to `logs/verify/$RUN_ID/` (`logs/` is ignored by git). Each drive `NAME`
leaves three files: `NAME.cmd` is the exact command, `NAME.out` is all output,
`NAME.exit` is the exit code. The model drive also writes `NAME/` with what
`ds_moe.py` saves under `LOGS`.

Proof standards for this repo:

- Drive the command a user runs. Do not call `rbd_combine_dispatch` from a one-off
  script and call that a proof of the benchmark.
- A pass needs exit code `0` and the lines that state the result, quoted from
  `NAME.out`. For the layer benchmark those are one
  `checking <mode> against plain: max relative error <e>` line per mode you named and
  one timing line per mode. An exit code alone is not proof.
- State which modes ran. A proof of `rbd` says nothing about `two_lane`.
- When a drive writes files (`--trace DIR`, `--record`, `--png`), list them with
  sizes as part of the proof.
- Report the dry run as a dry run. Say that timing and NCCL were not exercised.
- Do not weaken a failing check by raising a tolerance, dropping a mode or changing
  the recording. Report the failure with the line from `NAME.out`.

## Cleanup

`$V cleanup` sends `TERM` to the process groups this run started that are still alive
(each drive runs under `setsid`, its group id recorded in `logs/verify/$RUN_ID/.pgids`),
removes `logs/verify/$RUN_ID/scratch` if you made one, and lists the proof it kept.
Run it after every drive that failed or timed out, since a rank stuck in a gloo call
holds GPU memory. Never `pkill python`: the login node and its GPU are shared.

## Isolation

Two verification runs can go side by side: each dry run makes its own gloo init file
in a fresh temp directory and uses no fixed port, and each `RUN_ID` has its own proof
folder. They still share one 40 GB GPU with every other user of the login node, so
run GPU drives one at a time and keep `--hidden 256`.

## The real target: GPU nodes

The login node is a stand-in. These parts of a real run are not covered by it:

- NCCL over the Slingshot network (`module load nccl/2.29.2-cu13`, the `NCCL_*` and
  `FI_*` settings of `scripts/run_benchmark.sh`). The dry run uses gloo.
- `benchmark.utils.init_dist` and `check_node_layout`, which the dry run replaces.
- One GPU per rank and two real nodes. The dry run puts 4 ranks on one GPU.
- The env copy on `/dev/shm/spec-EP` that `~/conda_trick.sh` broadcasts.
- `deepep` and other modes that need NCCL or a special build.
- The full-size model and `bfloat16`.

To cover them, run a job step in an allocation. It costs GPU node-hours from account
`m5421_g`, so ask the user before launching, and pack every step you need into one
allocation:

```bash
OUT=logs/verify/$RUN_ID/cluster STEPS=micro salloc -N 2 -q interactive -t 00:10:00 \
    -C gpu --gpus-per-node=4 -A m5421_g bash -l scripts/jobs/baselines_replicas.sh
```

Each step writes `$OUT/<step>.out`; a failed step prints `##### <step> FAILED`. This
skill's generation run did not execute the cluster path.
