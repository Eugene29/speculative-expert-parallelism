# runs

Finds saved runs and describes them. A run is a directory that directly holds routing
recordings, profiler traces, phase-clock events, nsys reports, `.out` files or a
`meta.json`.

## When to use

- Find a run: `tools_ai/bin/runs list`, narrowed with `--kind`, `--since`, `--grep`.
- Search outside the repo's `logs/`: `--root DIR`, repeatable, such as
  `--root /pscratch/sd/e/eku/spec_ep/results`.
- Learn what one directory holds before using it: `tools_ai/bin/runs show DIR`. On a
  parent directory it lists the runs below.

## Reading the output

One `list` line is: date, path, kinds joined by `+`, rank count, shape or mode names, size.

- `routing`: `40 layers x 4096 tok x top8` is the shape of one rank's recording. The
  path is the `RUN_DIR` argument of the `benchmark.*` reports.
- `trace` and `events`: the names are the dispatch modes with a file `{mode}_rank{r}.json`.
- `meta`: the run saved its command, git commit, node count and `NCCL_*` settings.
  `show` prints the record.

## Gotchas

- The rank count of a trace run is the number of ranks traced, such as ranks 0 and 4 of
  an 8-rank job. The job's size is `world_size` in the record.
- Runs from before 2026-12-12 have no `meta.json`. Their settings are in their `.out`
  files, the job script, or the Notion page of the experiment.
- A run's date comes from `meta.json`, else from a date in its path, else from the
  directory's modification time.
- `git_dirty: true` in a record means the run's code differs from `git_commit`.
