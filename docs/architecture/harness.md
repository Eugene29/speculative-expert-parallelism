# Harness: modes, benchmarks, the model run and tests

How the algorithms of `src/` are checked, timed and run inside a real model. Back to
[overview.md](overview.md).

## Three levels of evidence

| Level | Entry point | Needs | Answers |
|---|---|---|---|
| Routing study | `python -m benchmark.<study>` | CPU, recorded routing | How many rows would cross between nodes? |
| Layer benchmark | `python -m benchmark.all2all.combine_dispatch RUN_DIR LAYER` | GPU nodes, recorded routing | Is each mode correct, and how long does one layer's round trip take? |
| Model run | `scripts/ds_moe.py` (via `scripts/run_ds.sh`) | GPU nodes, a checkpoint | What does a mode do to the whole forward? |

A new idea usually climbs these in order: count rows first, time one layer, then time
the model. Tests (`pytest`) and the login-node dry run only prove correctness.

## Modes (`benchmark/all2all/modes.py`)

The seam between the algorithms and everything that measures them.

```python
mode = build_mode("tutel:capacity_factor=1,degree=2", num_experts, gpus_per_node, local_group)
output = mode(tokens, weights, expert, route)
```

`build_mode` binds a mode's fixed arguments and settings, leaving the four per-call
arguments. The layer benchmark and the model both call the same returned function, so
a mode is the same code in both.

| Mode | Code | Rows between ranks |
|---|---|---|
| `plain`, `plain_fused` | `spec_ep.plain` | One per copy. |
| `rbd` | `spec_ep.rbd` | One per (token, other node), plus node-local copies. |
| `two_lane` | `spec_ep.two_lane` | As `rbd`, in two concurrent lanes. |
| `autoep` | DeepSpeed AutoEP (`baselines.py`) | One per copy, sorted by expert. |
| `tutel`, `ds_moe` | Tutel, DeepSpeed MOELayer (`baselines.py`) | A buffer padded to one capacity per expert. Can drop copies. |
| `xmoe` | X-MoE's own RBD (`xmoe.py`) | As `rbd`. Needs a patched checkout (`patches/`). |
| `deepep` | DeepEP (`baselines.py`) | One per (token, rank). Multi-node needs the patched build (`patches/`). |

Baseline libraries are imported only when their mode is built. Three more modes exist
only in the model and are built by `scripts/ds_moe.py`: `rbd_guests`,
`two_lane_placed` and `two_lane_swaps` ([placement.md](placement.md)).

## Layer benchmark (`benchmark/all2all/combine_dispatch.py`)

```
load one layer of recorded routing (benchmark/utils.py); random tokens and weights
optionally relabel the routing to replicas (--replicas RULE --budget N [--cover])
check   every mode against plain, with an expert that scales rows by expert id
time    --repeats rounds; modes alternate inside a round; a call counts as its slowest rank
trace   --trace DIR: one profiled call per mode  ->  benchmark/trace_report.py
```

The timed region includes each mode's own planning. `--expert identity` times
communication only; `--expert ffn` adds a real feed-forward block.
`benchmark/summarize.py` turns the printed output into Markdown tables.

## Model run (`scripts/ds_moe.py`)

DeepSpeed's AutoEP spreads a Qwen MoE's experts over the ranks. The DeepSpeed fork
(submodule `DeepSpeed/`, `deepspeed/module_inject/auto_ep_layer.py`) adds one hook:

```python
layer.combine_dispatch = mode     # AutoEPMoELayer; None means the layer's own path
```

When set, the layer's forward hands `(tokens, top_scores, run_experts, selected_experts)`
to it instead of doing its own dispatch. `set_mode()` in `ds_moe.py` installs a mode on
every MoE layer. A mode that delivers rows grouped by expert (`rbd`, `two_lane`) gets
`grouped_experts(layer)`, which skips the layer's sort.

```
load the model once on CPU; AutoEP places the experts (configs/qwen_ep{N}.json)
--record   save every rank's routing to LOGS/experts_rank{r}.pt
per mode   one untimed forward: logits against the first mode's, peak memory
time       --repeats rounds of one forward per mode, modes alternating
--profile  events (phase_clock) | torch | flops | comm
```

Model-only modes are objects with `for_layer(i)`, because they keep state across
layers (`GuestDispatch`, `PlacedDispatch`, `SwapDispatch`).

The default model is Qwen3.6-35B-A3B (256 experts, `k = 8`, 40 layers). The target
workload is Qwen3.5-397B-A17B, which needs 16 GPUs of 80 GB.

## Event clock (`spec_ep/phase_clock.py`)

Timing without a profiler. Code marks its steps with
`record_function("<mode>/<step>")`; while a `PhaseClock` is active each mark records a
CUDA event on the current stream.

| Span name | Becomes |
|---|---|
| `comm/<link>` | One comm event; link is `intra`, `inter` or `both`. `ops.all2all` opens these. |
| `wait/<name>` | Nothing: the transfer it waits for is already an event. |
| `<mode>/<step>` | Compute events, one per stretch of the stream. |
| (no span) | An async transfer registers itself with `in_flight(link, work)`. |

`totals(events)` gives comm, compute, overlapped and wall per rank, with
`wall = comm + compute - overlapped`. `write_trace` writes a Chrome trace for Perfetto.
This is what shows whether experts really ran under a transfer.

## Tests (`tests/`)

`tests/checks.py` holds the one end-to-end check the dispatch tests share:

- one process per rank over gloo, all on GPU 0,
- experts that scale a row by `1 + expert id` and assert their rows arrive grouped,
- an expected output each rank computes locally, in float64.

Layouts are `2_nodes` (the smoke test), `1_node`, `3_nodes` and `2_ep_groups`, each
looped over every variant, pilot rule and a set of adversarial routings (all tokens to
one rank, a rank with no tokens, only same-node experts, ...).

```
python -m pytest tests/test_rbd.py -m smoke     # during development
python -m pytest tests/                         # before a commit
```

`scripts/login_dry_run.py` runs the layer benchmark or the model script the same way,
with fake ranks on the login node. Its outputs are real; its timings mean nothing.

## Running on the cluster

- `scripts/run_benchmark.sh` and `scripts/run_ds.sh` set the NCCL and libfabric
  environment and launch under `srun`, one process per GPU. Outputs go to
  `logs/<timestamp>/`.
- `scripts/jobs/*.sh` are whole-allocation experiments: many steps, each with a time
  limit, run from a copy of the script saved next to its output.
- `logs/`, `models/`, `profiles/` and `archive/` are not in git. Recorded routing
  lives under `logs/`.
- `pip install -e . --no-build-isolation` makes `src/` importable as `spec_ep`.
  Benchmarks and scripts also need the repo root on `PYTHONPATH`.
