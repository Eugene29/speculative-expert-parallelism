# Architecture map

## What the code does

In a mixture-of-experts layer every token is processed by `k` experts, and the
experts are spread over GPUs. Each layer therefore has to send every token to the
ranks that hold its experts, run the experts, and bring the outputs back.

This repo implements two ways to do that round trip, plain all2all and
Redundancy-Bypassing Dispatch (RBD), plus two-lane, a variant of RBD, and two ways
to cut RBD's inter-node rows: replicas of experts, and guests pulled from other nodes
one layer ahead. It
benchmarks them against Tutel, DeepSpeed's MOELayer and AutoEP, X-MoE and DeepEP, on
routing recorded from a real model and inside the model itself. Features that were dropped and may come back are listed in
[todo.md](todo.md).

## Pages

| Page | Read it to learn |
|---|---|
| [concepts.md](architecture/concepts.md) | The vocabulary, one token's round trip step by step, and the assumptions. |
| [plain.md](architecture/plain.md) | The plain reference that RBD is checked and timed against. |
| [rbd.md](architecture/rbd.md) | How one RBD call works: planning, the `Plan`, the five stages, and the pilot rules. |
| [variants.md](architecture/variants.md) | What two-lane and guests change in an RBD call. |
| [benchmarks.md](architecture/benchmarks.md) | What each benchmark measures and how `combine_dispatch` runs. |

## Layers

Imports point one way: each layer imports only from the layers above it in this list.

1. **Shared operations: `src/ops.py`.** `all2all`, `all2all_async` and `gather_sum`.
   None knows which algorithm calls it.
2. **The two algorithms: `src/plain.py` and `src/rbd.py`.** They are peers; neither
   imports the other. `src/replicas.py` sits beside them: it only rewrites a routing
   before either runs, and imports neither.
3. **The RBD variant: `src/two_lane.py`.** It is built on `rbd.py` and `ops.py`.
   `src/guests.py` sits beside `replicas.py`: it rewrites a routing and moves weights,
   and imports no algorithm.
4. **Benchmarks: `benchmark/`.** Standalone scripts. The few helpers they share are
   in `benchmark/utils.py`.

`src/` installs as the package `spec_ep`.

## File map

| File | Role | Public names |
|---|---|---|
| `src/ops.py` | Operations shared by the algorithms. | `all2all`, `all2all_async`, `gather_sum` |
| `src/plain.py` | The plain reference. | `plain_combine_dispatch` |
| `src/rbd.py` | RBD: the plan, as five Triton kernels, and the five stages. GPU only. | `Plan`, `Merge`, `Expert`, `make_plan`, `with_meta`, `stage1_dispatch`, `run_direct`, `stage2_dispatch`, `run_experts`, `stage2_combine`, `stage1_combine`, `final_merge`, `rbd_combine_dispatch`, `PILOT_RULES` |
| `src/replicas.py` | Replicas of experts on other nodes: choosing them, routing to them, and rewriting a routing so the dispatch functions use them. | `RULES`, `choose_replicas`, `serving_node`, `replica_ids`, `relabel`, `inter_node_rows` |
| `benchmark/utils.py` | Launch, recorded routing, inputs, timing. | `init_dist`, `check_node_layout`, `load_routing`, `load_sample`, `expert_counts`, `make_inputs`, `time_ms` |
| `src/two_lane.py` | RBD with stage 1 in two lanes, and optionally the direct rows' experts under the network lane. | `two_lane_rbd_combine_dispatch` |
| `src/guests.py` | Guest experts: choosing a rank's guests from routing demand or from the pilots they remove, numbering them for RBD, and the pool that pulls their weights from the ranks that own them into slots all layers share. | `Guests`, `Request`, `remote_demand`, `choose_guests`, `pilot_credit`, `choose_guests_by_pilots`, `no_guests`, `home_ids`, `exchange_requests`, `GuestPool` |
| `src/swaps.py` | Expert swaps: rounds of swaps a rank can make at once, the mover that exchanges their weights GPU to GPU in place, and the seats after a round. | `pack_rounds`, `reseat`, `Mover` |
| `benchmark/all2all/modes.py` | Every dispatch-and-combine version behind one call, `mode(tokens, weights, expert, route)`. The layer benchmark and the model script both build their modes here. | `MODES`, `parse_mode`, `build_mode` |
| `benchmark/all2all/combine_dispatch.py` | Every mode against plain on recorded routing, optionally with replicas. | |
| `benchmark/all2all/baselines.py` | Tutel, DeepSpeed's MOELayer and AutoEP, and DeepEP behind the arguments of `plain_combine_dispatch`, with each library's settings as keyword arguments. | `tutel_combine_dispatch`, `ds_moe_combine_dispatch`, `autoep_combine_dispatch`, `capacity_kept`, `make_deepep_buffer`, `deepep_combine_dispatch` |
| `benchmark/all2all/xmoe.py` | X-MoE's own RBD code behind the same arguments. | `xmoe_combine_dispatch` |
| `benchmark/all2all/contention.py` | An all2all and expert compute alone and together on one GPU: what a pipeline can hide. | |
| `benchmark/replica_count.py` | Rows that cross between nodes under every replica rule, budget and routing. CPU only. | |
| `benchmark/hot_experts.py` | How stable the hot experts are across batches of recorded routing. | |
| `src/phase_clock.py` | Traces a forward as events on the GPU's clock, with CUDA events at the `record_function` marks and no profiler. An event is comm or compute, a comm event names its link (intra-node, inter-node or both), and every event carries the time another event ran beside it. A span named `comm/<link>` is a transfer, `wait/<name>` is a stream waiting for one, anything else is compute. | `PhaseClock`, `Event`, `in_flight`, `totals`, `write_trace` |
| `benchmark/trace_report.py` | GPU time by kind and a timeline picture from `combine_dispatch --trace`. | |
| `benchmark/all2all/even_vs_uneven.py` | One all2all with the recorded uneven split sizes against even split sizes. | |
| `benchmark/internode/` | Send, receive and all2all of expert weights within and between nodes, and loading them from host memory (`expert_load.py`). | |
| `benchmark/compute.py` | GEMM and Flash Attention compute, no communication. | |
| `benchmark/summarize.py` | Markdown tables from the outputs of `combine_dispatch` and `ds_moe` runs. | |
| `patches/` | Patches and build scripts for third-party code the baselines need: DeepEP across nodes over NVSHMEM, and X-MoE's two RBD fixes. | |
| `benchmark/plan_cost.py` | The compute cost of RBD's plan on one GPU, with every rank of the group emulated in one process. | |
| `benchmark/guest_choice.py` | The copies and pilots each way of choosing guests leaves, how evenly the nodes receive them, and how many guests a rank has to send, on recorded routing. CPU only. | |
| `benchmark/prefetch_bound.py` | What prefetched experts can save at best, on recorded routing: oracle guests and the linear bound on them, placements found by exact swaps under a node load cap, a held-out score, and the seats and swap sequences the model scripts take. | |
| `tests/checks.py` | The check the tests share: layouts, routings and the locally computed answer. One process per rank over gloo, all on GPU 0. | `LAYOUTS`, `Layout`, `run_check` |
| `tests/test_rbd.py`, `tests/test_two_lane.py` | RBD and two-lane through that check, for every pilot rule. | |
| `tests/test_guests.py` | Guests under RBD and two-lane through that check, for both placements and choices, and the pool against the owners' weights. | |
| `tests/test_swaps.py` | Swap rounds against the sequence applied one swap at a time, and the mover against the seat table. | |
| `tests/test_phase_clock.py` | The event clock on one GPU: compute events tile the run, a transfer in flight ends when its work does, and comm plus compute minus overlapped is the wall time. | |
| `tests/test_replicas.py` | Replica choice, routing and relabeling, on CPU. | |
| `scripts/`, `configs/` | Model-level runs through DeepSpeed: `scripts/ds_moe.py --modes` times the model with any mode of `modes.py` as its MoE layers' dispatch, and `--record` saves the routing. Its helpers are in `scripts/ds_utils.py`. `scripts/ds_guests.py` is the model mode `rbd_guests`. `scripts/jobs/gpu_prefetch.sh` is the job on Qwen3.5-397B-A17B, the target workload. `scripts/record_routing.py` records routing on many batches with Hugging Face, and `scripts/jobs/` holds the job scripts behind the experiment pages. | |

## Naming rules

- A name with a leading underscore is private to its file. Other files import only
  public names.
- A function stays in the file that uses it. It moves to a shared file only when a
  second, unrelated module needs it.
- A module built on top of another imports from it directly. Peers share through
  `ops.py`.

## Suggested reading order

1. `src/plain.py`: the whole round trip in its simplest form.
2. `src/rbd.py`: `rbd_combine_dispatch` and the five stages, treating `Plan` as given.
3. `src/rbd.py`: `make_plan` and its kernel, then `_fan_out`.
4. `src/two_lane.py`, then `src/guests.py`.
5. `benchmark/all2all/combine_dispatch.py`.
