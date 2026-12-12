# Architecture overview

Start here. This page says what the repo does, how its parts stack, and where each
file sits. The other pages go one level deeper:

| Page | Read it to learn |
|---|---|
| [concepts.md](concepts.md) | The vocabulary (copy, pilot, direct row, guest, seat, ...) and the assumptions every module makes. |
| [dispatch.md](dispatch.md) | How one layer's round trip works: plain, RBD and two-lane. |
| [placement.md](placement.md) | The three ways to cut inter-node rows: replicas, guests and swaps. |
| [harness.md](harness.md) | How the algorithms are checked, timed and run inside a real model. |

## The problem

In a mixture-of-experts (MoE) layer a router sends every token to `k` experts. Under
expert parallelism the experts are spread over GPUs, so every layer makes a round trip:

1. **dispatch**: send each token to the ranks that hold its experts,
2. run the experts,
3. **combine**: bring the outputs back and sum them per token, weighted by the router.

Links between nodes (Slingshot on Perlmutter) are much slower than links inside a
node (NVLink). The repo is about making that round trip cheaper, mostly by sending
fewer rows between nodes, and about measuring it honestly against other libraries.

## The one interface

Every way of doing the round trip, ours or a baseline's, is a function of this shape:

```python
combine_dispatch(tokens, weights, expert, route, ...) -> output

tokens:  [num_tokens, H]  tokens on this rank
weights: [num_tokens, k]  combine weight of each copy
expert:  (rows [n, H], expert_ids [n]) -> outputs [n, H]   # runs this rank's experts
route:   [num_tokens, k]  expert id of each copy
output:  [num_tokens, H]  weighted sum of each token's expert outputs
```

Every rank calls it at the same time (it is collective). Everything else in the repo
either implements this function, rewrites `route` before calling it, or measures it.

## Layers of the repo

```
 scripts/        the model: a Qwen MoE under DeepSpeed AutoEP, every MoE layer
                 calling one combine_dispatch                      (harness.md)
 benchmark/      one layer on recorded routing; CPU routing studies; microbenchmarks
                 benchmark/all2all/modes.py: every version behind one call
 ─────────────────────────────────────────────────────────────────────────────
 src/  (installs as the package spec_ep)

   placement: rewrite `route`, move weights            (placement.md)
     replicas.py   static second copies of experts on other nodes
     guests.py     experts borrowed for one layer, pulled one layer ahead
     swaps.py      experts exchanged for good between ranks

   dispatch: the round trip                             (dispatch.md)
     plain.py      one row per (token, expert); the reference
     rbd.py        one row per (token, other node) between nodes
     two_lane.py   RBD with inter-node and node-local rows in parallel

   shared
     ops.py          all2all, all2all_async, gather_sum
     phase_clock.py  trace a forward as comm and compute events
 ─────────────────────────────────────────────────────────────────────────────
 DeepSpeed/ Tutel/ DeepEP/   submodules: the model runtime and the baselines
 patches/                    patches and build scripts for third-party code
```

Imports only point down. Within `src/`:

- `ops.py` imports `phase_clock.py` and nothing else of the package.
- `plain.py` and `rbd.py` are peers on top of `ops.py`. `two_lane.py` reuses the
  stages of `rbd.py`.
- The placement modules import no dispatch algorithm. They change which expert id a
  copy is routed to, and the dispatch functions run unchanged on the result. This is
  the main trick of the codebase; see [placement.md](placement.md).

## File map

### `src/` (package `spec_ep`)

| File | Role | Entry points |
|---|---|---|
| `ops.py` | Variable-size all2all, its non-blocking form, and the merge kernel. | `all2all`, `all2all_async`, `gather_sum` |
| `plain.py` | The reference round trip. | `plain_combine_dispatch` |
| `rbd.py` | Redundancy-Bypassing Dispatch: a plan in Triton kernels and five stages. GPU only. | `rbd_combine_dispatch`, `make_plan`, `Plan` |
| `two_lane.py` | RBD with stage 1 as two concurrent all2alls. | `two_lane_rbd_combine_dispatch` |
| `replicas.py` | Choose replicas, pick the node that serves each copy, relabel the routing. Pure tensor code, no communication. | `choose_replicas`, `serving_node`, `replica_ids`, `relabel` |
| `guests.py` | Choose a rank's guests, number them, and pull their weights from the owners. | `choose_guests`, `choose_guests_by_pilots`, `exchange_requests`, `GuestPool` |
| `swaps.py` | Pack swaps into rounds, move the weights in place, track seats. | `pack_rounds`, `Mover`, `reseat` |
| `phase_clock.py` | Events on the GPU's clock from `record_function` marks, without a profiler. | `PhaseClock`, `in_flight`, `totals`, `write_trace` |

### `benchmark/`

| File | Role |
|---|---|
| `all2all/modes.py` | The registry: `build_mode("name:key=value")` returns a `mode(tokens, weights, expert, route)`. |
| `all2all/combine_dispatch.py` | The layer benchmark: every mode checked against plain, then timed, on recorded routing. |
| `all2all/baselines.py`, `all2all/xmoe.py` | Tutel, DeepSpeed MOELayer, AutoEP, DeepEP and X-MoE behind the same arguments. |
| `utils.py` | Launch from SLURM, load recorded routing, random inputs, timing. |
| `replica_count.py`, `guest_choice.py`, `hot_experts.py`, `activation_spread.py`, `rbd_benefit.py`, `prefetch_bound.py` | Routing studies on CPU: count rows instead of timing them. `prefetch_bound.py --placements` also writes the seats and swap sequences the model scripts take. |
| `plan_cost.py`, `compute.py`, `all2all/contention.py`, `all2all/even_vs_uneven.py`, `internode/` | Microbenchmarks, one question each. |
| `summarize.py`, `trace_report.py` | Tables and pictures from run outputs. |

### `scripts/`, `configs/`, `tests/`

| File | Role |
|---|---|
| `scripts/ds_moe.py` | The model run: load the model once, then check, time and trace a forward under every mode. `--record` saves the routing. |
| `scripts/ds_guests.py`, `ds_placed.py`, `ds_swaps.py` | The model-only modes `rbd_guests`, `two_lane_placed` and `two_lane_swaps`. |
| `scripts/ds_utils.py` | Rank bookkeeping, the routing hook and profilers for `ds_moe.py`. |
| `scripts/hf_forward.py`, `record_routing.py` | Hugging Face baseline with no expert parallelism; routing of many batches. |
| `scripts/login_dry_run.py` | Fake ranks on the login node's one GPU over gloo: checks that code runs, never timing. |
| `scripts/run_ds.sh`, `run_benchmark.sh`, `jobs/` | NCCL environment and `srun` lines; `jobs/` holds whole-allocation experiment scripts. |
| `configs/qwen_ep{N}[_rbd].json` | DeepSpeed configs: AutoEP over N ranks, optionally with RBD as its backend. |
| `tests/checks.py` | The shared end-to-end check: one process per rank over gloo, experts that scale by `1 + id`, a locally computed answer. |
| `tests/test_*.py` | One file per `src/` module that has tests: `rbd`, `two_lane`, `replicas`, `guests`, `swaps`, `phase_clock`. |

## Reading order

1. `spec_ep/plain.py`: the whole round trip in 40 lines.
2. `spec_ep/rbd.py`, bottom up: `rbd_combine_dispatch`, then the stage functions, taking
   `Plan` as given. Then `make_plan` and its kernels.
3. `spec_ep/two_lane.py`: the same stages in another order.
4. `spec_ep/replicas.py`, then `spec_ep/guests.py` and `spec_ep/swaps.py`.
5. `benchmark/all2all/modes.py`, then `combine_dispatch.py`.
6. `scripts/ds_moe.py`: `set_mode` and `main`.

Module docstrings are the detailed reference. Each one ends with a `Usage:` section
giving the exact commands.
