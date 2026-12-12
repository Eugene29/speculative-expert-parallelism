# spec-EP verification map

This directory is the maintained source for verifying what a user of spec-EP can run.
Read this index before driving anything, then use the matching feature file as the
recipe. `docs/architecture/` explains how the code works; this map only says how to
drive it and what proves it.

## Baseline preconditions

- Repo root, on a Perlmutter login node, outside any SLURM job.
- `export RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)` and `V=.claude/skills/verify-spec-ep/verify.sh`.
- `$V doctor` printed no `FAIL`. A `FAIL` on free GPU memory blocks the model drive;
  the layer drives and the smoke test fit in about 5 GiB.
- The recorded routing `logs/2026_oct/2026-10-16_14-07-50/` exists (8 ranks, 40 layers
  of Qwen3.6-35B-A3B). Recipes call it `$R`.
- `PY=/global/cfs/cdirs/m5421/eku/envs/spec-EP/bin/python` and `E=logs/verify/$RUN_ID`.

## Driving conventions

- Every command goes through `$V`, so it leaves `NAME.cmd`, `NAME.out` and `NAME.exit`
  in `$E`. Give each drive of one run its own `NAME`.
- GPU drives run one at a time. They are 4 fake ranks on the one shared login GPU,
  laid out as 2 nodes of 2 GPUs.
- Keep `--hidden 256` on layer drives and the tiny checkpoint on model drives.
- Run `$V cleanup` after a drive that failed or timed out.

## Proof and skip reporting

- A pass is exit code `0` plus the result lines the recipe names, quoted from `NAME.out`.
- Name the modes that ran. A proof of one mode says nothing about another.
- When a drive writes files, list them with sizes.
- Timings from the login node are not results. Say the run was a dry run over gloo.
- If a drive cannot run (no GPU memory, missing checkpoint), report the command and
  the unmet precondition. Do not report it as verified through another feature.

## Feature entry contract

Each feature file has an H1, one paragraph, then four H2 sections in this order:
`Sub-features`, `How to get to it (user POV)`, `Driving it with verify.sh`, `Gotchas`.

## Features

- [Layer benchmark](./layer-benchmark.md): every dispatch mode on one layer of recorded routing, checked against plain.
- [Replicas on the layer](./replicas.md): the layer benchmark with routing relabeled to replicas, and the CPU count report.
- [Traces](./traces.md): per-mode profiler traces of the layer and the report that reads them.
- [Model run](./model-run.md): a Qwen MoE under DeepSpeed AutoEP with a mode on every MoE layer, including guests.
- [Routing studies](./routing-studies.md): CPU reports on recorded routing, and the summary table.
- [Tests](./tests.md): the pytest suite.

Not mapped yet: `benchmark.all2all.contention`, `benchmark.all2all.even_vs_uneven`,
`benchmark/internode/*`, `benchmark/compute.py`, `benchmark.activation_spread`,
`visualization/`, the model-only modes `two_lane_placed` and `two_lane_swaps`, and
the baselines `autoep`, `tutel`, `ds_moe`, `xmoe`, `deepep` on the layer benchmark.
