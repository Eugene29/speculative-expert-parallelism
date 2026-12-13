# profile

Reads torch-profiler traces, `{mode}_rank{r}.json`, from the layer benchmark
(`combine_dispatch --trace`) and from the model (`ds_moe.py --profile torch`). Find them
with `tools_ai/bin/runs list --kind trace`.

## When to use

- Where a forward's time went: `overview TRACE`.
- What happened at a moment, such as an idle gap that `overview` lists:
  `window TRACE --start A --end B`, with `--cpu` to see what the CPU was doing.
- Why a step is slow on the GPU: `kernels TRACE --step PATH`.
- What differs between two modes or two runs: `compare A B`.
- Whether one rank holds the others back: `ranks DIR MODE`.

## Reading the output

- Times are ms from the start of the `forward` span. Only events inside it count.
- A step is a `record_function` span. Indented rows are steps inside the row above, and
  `--step` takes the full path, such as `"plain/dispatch > nccl:all_to_all"`.
- `gpu`, `comm`, `compute`: time the step's own GPU events run, steps inside it included.
  The top-level rows and `(outside any step)` add up to GPU busy.
- `comm` is NCCL and DeepEP kernels. `hidden` comm overlaps compute or copy on another
  stream; `exposed` comm does not.
- `limit`: `comm` when comm kernels run for half the step's wall or more; `CPU` when the
  GPU is idle for half of it or more; `GPU` when launches wait 0.1 ms or more on average.

## Gotchas

- `wall` is CPU-side. A step that syncs with the GPU (`.item()`, a copy to the host)
  waits there for every kernel queued before it, so its `wall` holds other steps' GPU
  time. Rank steps by `gpu`, and read a large `wall` with a small `gpu` as a sync.
- An NCCL kernel runs from its launch until its peers are done, so `comm` time includes
  waiting for the slowest rank.
- The profiler slows the forward, most where kernels are tiny. Use these numbers for
  where time goes; take timings from the unprofiled rounds or `--profile events`.
- `(outside any step)` is everything the code does not label, such as attention.
- Events traces (`events/{mode}_rank{r}.json`) are another format and are not read here.
