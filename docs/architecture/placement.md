# Placement: replicas, guests and swaps

RBD sends one pilot per (token, other node its experts are on). The three modules here
remove pilots by changing where experts can be served. Terms are in
[concepts.md](concepts.md). Back to [overview.md](overview.md).

## The shared trick: relabel the routing

None of these modules touches the dispatch code. Each one produces a lookup table
from expert id to the id that serves it, and the layer runs the unchanged dispatch on
`table[route]`:

```python
rbd_combine_dispatch(tokens, weights, expert, table[route], new_num_experts, ...)
```

The table keeps experts contiguous per rank, which is the one thing dispatch assumes.
Replicas and guests do it by growing every rank's block of ids (the grown numbering);
swaps do it by permuting ids (seats). The expert function then maps the id it is
called with back to the right weights.

A pilot disappears only when *every* copy behind it is served on a node the token
visits anyway. So the best experts to place are not simply the busiest ones. Each
module therefore has a rule that counts copies (good for plain) and one that counts
pilots (good for RBD).

## At a glance

| | Replicas | Guests | Swaps |
|---|---|---|---|
| File | `spec_ep/replicas.py` | `spec_ep/guests.py` | `spec_ep/swaps.py` |
| Idea | A node keeps second copies of other nodes' experts. | A rank borrows hot experts of other nodes for one layer. | Two ranks exchange experts for good. |
| Lifetime | Fixed before the run. | One layer, then overwritten. | Permanent; placement drifts over forwards. |
| Extra memory | `budget` experts per node per layer. | `slots` experts per rank, shared by all layers. | None. |
| Weights move | Not implemented: emulated by rerouting. | GPU to GPU, one layer ahead. | GPU to GPU, in place, after a layer has run. |
| Chosen from | A routing sample (oracle or static). | Routing demand: speculative, static or oracle. | An offline search over recorded routing. |
| Table | `ids[dest, route]` | `Guests.grown[route]` | `seat[route]` |
| Runs in | Layer benchmark, `--replicas`. | Model, mode `rbd_guests`. | Model, modes `two_lane_placed` and `two_lane_swaps`. |

## Replicas (`spec_ep/replicas.py`)

Pure tensor code with no communication, so it also runs in the CPU studies.

```
choose_replicas(route, source_node, E, num_nodes, budget, rule) -> held [num_nodes, E]
serving_node(route, source_node, held, cover)                   -> dest [num_tokens, k]
replica_ids(held, G)                                            -> ids, grown num_experts
relabel(route, dest, ids)                                       -> route in the grown numbering
```

Rules of `choose_replicas`: `copies` (busiest experts), `pilots` (greedy on a node's
own pilots), `cover` (greedy on all pilots under cover routing), `ring` (the next
node's experts; needs no statistics).

`serving_node` with `cover=True` tries every set of nodes per token and takes the
smallest that holds all its experts, so a replica also helps tokens that merely pass
through its node.

## Guests (`spec_ep/guests.py`)

The "speculative" part of the repo's name. While the attention between two MoE layers
runs, the network is idle; guests use that time to move the next layer's hot experts
next to the tokens that will ask for them.

```
1. remote_demand(route)          how often this rank's tokens ask for each remote expert
2. choose_guests(demand)         most demand first            (removes the most copies)
   choose_guests_by_pilots(route) most pilot credit first     (removes the most pilots)
3. exchange_requests(slot_expert) every rank learns which of its experts to send to whom
4. GuestPool.fetch(weights, request)  start the transfer; returns at once
   GuestPool.wait()                    the next layer waits only if it must
```

`GuestPool` owns a CUDA stream and a process group of its own, so a fetch neither
blocks the main stream nor queues behind a layer's all2alls.

In the model (`scripts/ds_guests.py`) the routing in step 1 comes from one of:

| Source | Routing used to choose layer `i + 1`'s guests |
|---|---|
| `speculative` | Layer `i + 1`'s router applied to the tokens entering layer `i`'s MoE. A prediction; needs no recording. |
| `static` | A recording of another batch. The same guests for every batch. |
| `oracle` | A recording of this batch. The best any prediction could do. |

## Swaps (`spec_ep/swaps.py`)

Which experts share a node is an accident of their ids. Swapping experts between
nodes can bring experts that fire together onto one node, at no cost in memory.

```
offline   benchmark/prefetch_bound.py --placements   a swap sequence per layer
1. pack_rounds(pairs, L, per_rank)   cut the sequence into rounds that can travel at once
2. Mover.swap(layer, weights, round) move one round's weights in place; returns at once
3. reseat(seat, round)               the seat table after the round
   Mover.wait(layer)                 before the layer's next forward
```

Like `GuestPool`, `Mover` has its own stream and process group. A layer swaps one
round after it has run and uses the new seats in the next forward.

Two model modes use seats:

- `two_lane_placed` (`scripts/ds_placed.py`) relabels the routing to a fitted placement
  without moving weights. Its logits are meaningless; it only answers what a
  placement would be worth in time.
- `two_lane_swaps` (`scripts/ds_swaps.py`) really moves the weights, a round per layer
  and forward, so the logits stay correct.

## How the pieces feed each other

```
scripts/ds_moe.py --record ──► experts_rank{r}.pt  (recorded routing)
                                   │
        ┌──────────────────────────┼─────────────────────────────┐
        ▼                          ▼                             ▼
 CPU studies               benchmark/prefetch_bound.py     static / oracle guests
 (replica_count,           --placements FILE               (ds_guests.py)
  guest_choice, ...)               │
 judge a rule before               ▼
 GPU time is spent         ds_moe.py --placements FILE
                           (two_lane_placed, two_lane_swaps)
```
