# RBD variants: two-lane and guests

Back to the [architecture map](../architecture.md).

Both keep RBD's plan. Two-lane changes how rows travel, and guests change which rows
there are. Each is one file built on public names, and each takes the arguments of
`rbd_combine_dispatch`.

## Two-lane: `src/two_lane.py`

RBD's stage 1 is one all2all over `ep_group` that carries two kinds of rows: direct
rows, whose expert is on the source's node, and pilots, which cross between nodes.
Two-lane sends them in two all2alls that run at the same time: direct rows over
`local_group`, pilots over `ep_group`. The same split applies on the way back.

1. `make_plan(lanes=2)` orders the stage 1 rows so that each lane's rows are one
   block: pilots first, then direct rows, on both the send and the receive side.
2. `two_lane_rbd_combine_dispatch` starts both lanes with `all2all_async` in place of
   `stage1_dispatch` and `stage1_combine`.
3. `stage2_dispatch`, `stage2_combine` and `final_merge` run unchanged.

With `early` the experts do not wait for the network lane. The direct rows arrive
over NVLink in under a millisecond while the pilots take two to three, and their
outputs are not needed before the pilot sums are back. So the experts run on a share
`early` of the direct rows while the pilots travel out, and on the rest while the
pilot sums travel back. No transfer is added and the expert function is called up to
three times. NCCL moves rows with GPU kernels of its own, which slow down under the
experts, and splitting the expert call has a cost of its own, so most of the overlap is paid back: on the 400B
model's first 30 layers on 2 nodes, 170 ms of overlap per forward bought 33 ms.

The slice pipeline (`src/pipeline.py`, commit c730d7e) was removed: it lost to two-lane
at every size but one (Plan 01).

## Guests: `src/guests.py`

A guest is an expert of another node that a rank runs itself for one layer, from
weights it pulls from the rank that owns them. A copy routed to a guest stays on its
node, so guests of the experts a node asks other nodes for most remove pilots.

1. `remote_demand` counts how often a rank's tokens ask for each expert of another
   node, in any routing: the layer's own, a recording, or a prediction.
2. `choose_guests` makes the experts in most demand guests, which removes the most
   copies. Unique placement adds the demand of a node's ranks, and the node's rank q
   takes the hottest experts e with `e % G == q`, so no two ranks of a node pull the
   same one. Redundant placement lets every rank take its own hottest experts, with no
   collective. `choose_guests_by_pilots` ranks experts by `pilot_credit`, the pilots a
   guest of them helps remove, in a few rounds. With `balance > 0` it weights that
   credit by how many pilots the expert's node receives, which takes guests from the
   busiest node first.
3. A guest is a new expert id after its rank's own experts, the numbering of
   `replicas.py`, so `rbd_combine_dispatch` runs unchanged on `Guests.grown[route]`.
4. `exchange_requests` tells every rank which guests the others want: one all-gather
   and one host sync, which gives the split sizes of the transfer.
5. `GuestPool` holds one set of `slots` experts, which every layer overwrites: a
   layer's guests are discarded once it has run. `fetch` fills the slots from the
   owners in one all2all per weight tensor, on a side stream and a communicator that
   nothing else uses, and starts only after the work queued so far, which may still
   read the last guests. `wait` makes the stream wait for the transfer.

In the model (`scripts/ds_guests.py`, mode `rbd_guests`) all layers share one pool, so
guests take `slots` experts of GPU memory whatever the depth. When MoE layer i has
finished, every rank starts pulling layer i + 1's guests, so the weights travel under
the attention between the two layers, while the network is idle. They come from layer i + 1's router applied
to layer i's tokens (speculative), from a recording of another batch (static), or of
this batch (oracle). The recorded sources know their transfers when the mode is built
and add no sync per layer; their layer 0 guests travel after the last layer of the
forward before. The expert call runs a rank's experts and its guests in one output by
launching DeepSpeed's grouped GEMM kernel once per weight tensor, with no host sync. It
runs on two-lane RBD by default: a guest turns a pilot into same-node rows, which the
all2all over all ranks carries slowly and the node's own communicator does not.

On the 400B model at 4,096 tokens per rank guests do not pay. One guest per rank is
what arrives inside the attention between two MoE layers (6.1 ms on the slowest rank,
4 nodes); it removes 1.5% of the pilots and the forward does not change. More guests
arrive late and slow the forward down. No choice of 4 guests per rank removes more
than 4 to 12% of a layer's pilots, by a linear bound, since a pilot goes only when all
of a token's copies on that node are guests (400B 01, 400B 02).

## Swaps: `src/swaps.py`

A swap exchanges two experts of different ranks for good. It costs no memory, and it
changes the pilots of every token routed to either expert, on every node. A sequence
of swaps leads to a placement in which experts that fire together share a node.

1. `benchmark/prefetch_bound.py --placements` fits the sequence to a recording, per
   layer: a descent by the best exact swap on the pilots of all tokens, under a cap
   on the copies a node's experts get. Without the cap the hot experts gather on one
   node, which then does twice the expert work, and the gain is gone. Swaps inside a
   node follow, which deal each node's experts to its ranks by load.
2. A seat is a rank's place for one expert, `rank * L + place`. `seat [E]` gives every
   expert's seat. A layer runs RBD unchanged on `seat[route]`.
3. `pack_rounds` cuts the sequence into rounds: swaps that share no seat, at most
   `per_rank` per rank. Swaps that share a seat keep their order.
4. `Mover.swap` moves one round's weights in one all2all per weight tensor, on a side
   stream and a communicator of its own, into a staging buffer and then over the
   seats. It starts after the work queued so far. `Mover.wait` makes a stream wait.
5. `reseat` gives the seats after a round.

In the model (`scripts/ds_swaps.py`, mode `two_lane_swaps`) every layer starts its next
round when it has finished a forward, so the weights travel under the attention that
follows and the layer uses its new seats in the next forward. Nothing is predicted.
`scripts/ds_placed.py` (mode `two_lane_placed`) times a placement without moving
weights, on the recorded routing; it and the real swaps time alike (1.823 and 1.816 s).

On the whole 400B model on 4 nodes, swaps toward a placement fit to another text take
the forward from 2.011 to 1.816 s, 1.11x, after 41 forwards of 2 swaps per rank and
layer. A placement fit to the timed batch itself gives 1.12x to 1.19x. On 2 nodes
swaps leave 88% of the pilots even when fit to the batch, so they are a 4-node tool
(400B 02).

A side stream reads the index tensors it was given after the call that queued the
work has returned. `Mover` and `GuestPool` keep them: once freed, the main stream
reuses their memory before the side stream has read them.

The earlier design loaded guests from pinned host memory into `slots` rows of every
layer's weights (commit c730d7e): `layers * slots` experts of GPU memory and a copy of
the other nodes' experts in host memory.
