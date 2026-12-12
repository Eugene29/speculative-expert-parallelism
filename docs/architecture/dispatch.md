# Dispatch: plain, RBD and two-lane

How one layer's round trip works in each of the three algorithms of `spec_ep/`. Terms are
in [concepts.md](concepts.md). Back to [overview.md](overview.md).

## Shared operations (`spec_ep/ops.py`)

| Function | What it does |
|---|---|
| `all2all(rows, send, recv, group)` | Rows grouped by destination rank go out; rows grouped by source rank come back. `send` and `recv` are per-rank row counts. Blocks. |
| `all2all_async(...)` | The same, but returns a `wait()` at once, so work on another group or on this rank overlaps the transfer. |
| `gather_sum(src, index, weight)` | `out[r] = sum_j weight[r, j] * src[index[r, j]]`, skipping index `-1`. One Triton kernel; this is every merge in RBD. |

Both all2alls tag their transfer `comm/<link>` for the event clock
([harness.md](harness.md)). Sending the outputs back is the same all2all with `send`
and `recv` exchanged, which is why a plan only stores one pair per stage.

## Plain (`spec_ep/plain.py`)

The reference. One row per copy, one all2all each way, no notion of nodes.

```
plan      sort the copies by destination rank; exchange counts; send the expert ids
dispatch  all2all(tokens[copy_token])
experts   expert(inputs, expert_ids)          rows in arrival order
combine   all2all(outputs) back
merge     scale by weight and index_add_ per token   (gather_sum if fused_merge)
```

Every other mode is checked against plain's output and reported against its time.

## RBD (`spec_ep/rbd.py`)

Redundancy-Bypassing Dispatch, after X-MoE (arXiv 2508.13337). A token crosses to
another node once, as a pilot, however many of its experts live there.

### One token's trip

```
 node A                                   node B
 ┌─────────────────────────┐              ┌──────────────────────────┐
 │ source rank             │   stage 1    │ pilot rank               │
 │   token ────────────────┼── pilot ────►│   reads the routing from │
 │     │                   │  ep_group    │   the row itself         │
 │     │ stage 1           │              │     │ stage 2            │
 │     ▼ direct rows       │              │     ▼ local_group        │
 │ expert ranks on A       │              │ expert ranks on B        │
 └─────────────────────────┘              └──────────────────────────┘
```

The way back mirrors it: stage 2 outputs return to the pilot rank, which scales and
sums them into one row per pilot; that row and the direct outputs return to the
source rank, which sums each token's rows.

### The call

`rbd_combine_dispatch` is a plan and five stages. Four data all2alls in total.

| Step | Function | Group | What moves |
|---|---|---|---|
| plan | `make_plan` | `ep_group` | Only counts. One small all2all, one host sync. |
| 1 | `stage1_dispatch` | `ep_group` | Direct rows and pilots, each with the token's routing and weights appended. |
| | `run_direct` | | Experts run on the direct rows. |
| 2 | `stage2_dispatch` | `local_group` | Each pilot's copies to the experts on this node. |
| | `run_experts` | | Experts run on the stage 2 rows. |
| 3 | `stage2_combine` | `local_group` | Stage 2 outputs back to the pilot rank, summed per pilot. |
| 4 | `stage1_combine` | `ep_group` | Pilot sums and direct outputs back to the source rank. |
| 5 | `final_merge` | | Weighted sum per token. |

Three design choices explain most of the code:

- **Rows carry their own routing.** A stage 1 row is the token followed by its route
  and weights (`with_meta`). The pilot rank plans stage 2 from the rows that arrived
  (`_fan_out`), so no second planning exchange and no second host sync are needed.
- **Weights are applied where copies are gathered.** The pilot rank scales stage 2
  outputs; the source rank scales direct outputs. Pilot sums cross the network
  already scaled, so `final_weight` is 1 for them.
- **Experts get rows grouped by expert.** The plan orders the rows each rank's experts
  receive by expert id, so the expert function needs no sort. It is called twice per
  layer: on the direct rows and on the stage 2 rows.

### The plan

`make_plan` is five Triton kernels around one exchange of counts:

```
_plan_kernel     per token: classify each copy (direct / pilot / behind a pilot),
                 count rows per destination with atomic adds
all_to_all       ranks exchange the count tables                 ← the only comm
_layout_kernel   counts → every split size and prefix sum
_place_kernel    every stage 1 row's place in the send buffer
sizes.tolist()                                                   ← the only host sync
_group_kernel    order the rows this rank's experts get by expert
(_fanout_kernel  runs later, in stage 2, on the pilots that arrived)
```

Expert ids are never sent: rows of one bucket share an expert, so the counts give the
ids. The `Plan` fields are documented one per line in the class.

### Pilot rules

Which rank on the other node receives a pilot (`pilot_rule`):

| Rule | Pilot rank | Trade-off |
|---|---|---|
| `rail` (default) | The rank with the source rank's local index. | Pilots spread evenly over a node's ranks. Costs one more NVLink hop when that rank holds none of the token's experts. |
| `first` | The rank of the token's first copy on that node. | Ranks with popular experts receive the most pilots. |

## Two-lane (`spec_ep/two_lane.py`)

Stage 1 of RBD mixes two kinds of rows in one all2all: pilots, which need the
network, and direct rows, which only need NVLink. Two-lane sends them as two all2alls
that run at the same time:

```
network lane   ep_group      pilots only; ranks of one node exchange nothing
local lane     local_group   direct rows
```

`make_plan(lanes=2)` orders the stage 1 buffer as pilots, then direct rows, so each
lane is one contiguous block and nothing is copied to split or join them. Stage 2 and
the final merge are RBD's own functions. A call makes six data all2alls.

With `early=<share>` the experts also stop waiting for the network: they run on that
share of the direct rows while the pilots travel out, and on the rest while the pilot
sums travel back.

```
out    local lane ──► experts on direct rows[:cut]
       network lane ─────────────────────────────►
       stage 2 dispatch, experts, stage 2 combine        (as in RBD)
back   network lane ─────────────────────────────►
       experts on direct rows[cut:] ──► local lane
       final merge
```

## Where the variants plug in

- A placement module rewrites `route` and `num_experts`, then calls any of the three
  functions unchanged ([placement.md](placement.md)).
- `benchmark/all2all/modes.py` wraps each function as a mode
  ([harness.md](harness.md)).
- DeepSpeed's fork can call `rbd_combine_dispatch` directly as its `comm_backend:
  "rbd"` (`configs/qwen_ep*_rbd.json`).
