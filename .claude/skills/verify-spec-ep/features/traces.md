# Traces

The layer benchmark writes one profiler trace per mode and rank with `--trace DIR`.
`benchmark.trace_report` turns a trace directory into per-mode GPU time, CPU-side
phases and a timeline picture.

## Sub-features

- `trace-write` writes `DIR/{mode}_rank{r}.json`, one profiled call per mode.
- `trace-report` prints, per mode, the span from first to last GPU event, GPU time by kind and the phases.
- `trace-png` draws the timelines with `--png FILE`.

## How to get to it (user POV)

- Add `--trace DIR` to a layer benchmark command.
- Run `python -m benchmark.trace_report DIR [--modes ...] [--rank R] [--png FILE]`.
- Open a `.json` in Perfetto.

## Driving it with verify.sh

Preconditions: the baseline of [README.md](./README.md).

- **Write traces.** Run `$V layer trace --trace $E/traces --expert ffn --modes plain rbd`.
  `trace.out` ends with `traces: $E/traces/{mode}_rank{r}.json`, and `ls -la $E/traces`
  shows 8 files, `plain_rank0..3.json` and `rbd_rank0..3.json`, each about 180 to 200 kB.
- **Report.** Run `$V run trace_report $PY -m benchmark.trace_report $E/traces --png $E/traces.png`.
  `trace_report.out` has a block per mode starting `rbd: <ms> ms from first to last GPU event`
  with a `CPU-side phases:` line that names `rbd_plan`, `rbd_stage1_dispatch`,
  `rbd_experts`, `rbd_stage2_dispatch`, `rbd_stage2_combine`, `rbd_stage1_combine` and
  `rbd_final_merge`. It ends with `timelines: $E/traces.png`, and that file exists.

## Gotchas

- `TAIL=25` shows only profiler shutdown noise for the trace drive. Read the `traces:`
  line with `grep`.
- The phase names are the proof that every RBD stage ran. The milliseconds are not results.
- Traces stay in `$E`; cleanup keeps them.
