# Concepts

The words the code and its docstrings use, and the assumptions every module makes.
Back to [overview.md](overview.md).

## Layout

| Term | Meaning |
|---|---|
| rank | One process with one GPU. |
| node | A machine holding `G` ranks (4 on Perlmutter). Ranks of a node talk over NVLink; nodes talk over the network. |
| `ep_group` | The process group whose ranks hold one layer's experts. `None` means all ranks. |
| `local_group` | The process group of this rank's node. |
| home | The rank (or node) an expert lives on in the model as loaded. |

Letters used throughout: `E` experts in total, `W` ranks, `G` ranks per node,
`L = E // W` experts per rank, `H` token width, `k` experts per token.

## Rows

| Term | Meaning |
|---|---|
| route | `[num_tokens, k]` expert ids the router picked for each token. |
| copy | One (token, expert) pair. A token has `k` copies. Plain sends one row per copy. |
| direct row | A copy whose expert is on the token's own node. It goes straight to the expert's rank. |
| pilot | The one row RBD sends between nodes per (token, other node). |
| pilot rank | The rank on the other node that receives the pilot and copies it to the token's experts there. |
| replica (RBD sense) | A copy a pilot rank makes inside its node, in stage 2. |
| stage 1 / stage 2 | Stage 1 crosses nodes over `ep_group`. Stage 2 stays inside a node over `local_group`. |
| plan | Every index, split size and weight of one call, built before any token moves (`rbd.Plan`). |

An example with `k = 8`, two nodes, a token on node A whose experts are 3 on A and 5
on B:

| | rows A → B | rows inside A | rows inside B |
|---|---|---|---|
| plain | 5 | 3 | 0 |
| RBD | 1 pilot | 3 direct | 5 stage 2 copies |

The count of pilots, summed over tokens, is the number most of the repo tries to push
down. "Copies" (the plain count) and "pilots" (the RBD count) are reported side by
side in every routing study.

## Placement

| Term | Meaning |
|---|---|
| replica (placement sense) | A static second copy of an expert held by a node that is not its home (`replicas.py`). Not the same thing as RBD's stage 2 replicas. |
| `held` | `[num_nodes, E]` bool table: which node holds which expert, at home or as a replica. |
| source routing / cover routing | Two ways to use replicas. Source: a copy stays on the token's node if it can. Cover: a token picks the fewest nodes that together hold all its experts. |
| guest | An expert of another node whose weights a rank holds for one layer only (`guests.py`). |
| slot | A rank's place for one guest. All layers share the same slots. |
| unique / redundant | Guest placements: a node's ranks split the guests between them, or every rank picks its own. |
| seat | A rank's place for one expert, `rank * L + place`. `seat[e]` starts as `e` and changes when experts are swapped (`swaps.py`). |
| swap, round | A swap exchanges the experts of two seats for good. A round is a set of swaps that can travel at once. |
| grown numbering | Expert ids after every rank's block grew from `L` to `L + slots` (or `L +` replica slots). A guest or replica is a new id after its rank's own experts. |
| oracle / static / speculative | Where a choice of guests or replicas comes from: the batch itself (an upper bound), another recorded batch, or the next layer's router applied one layer early. |

## Measurement

| Term | Meaning |
|---|---|
| mode | One named `combine_dispatch` version with its settings, e.g. `tutel:capacity_factor=1,degree=2`. |
| recorded routing | `RUN_DIR/experts_rank{r}.pt`, a `[layers, tokens, k]` tensor of expert ids from a real forward. Benchmarks replay it with random tokens. |
| comm / compute event | What `phase_clock` splits a forward into. A comm event names its link: `intra`, `inter` or `both`. |
| overlapped | Time during which two events ran at once. `wall = comm + compute - overlapped`. |

## Assumptions every module makes

- **Contiguous experts.** Expert `e` lives on rank `e // L`. Placement modules keep
  this true by renumbering, never by breaking it.
- **Contiguous nodes.** Ranks are numbered node by node, `G` per node, and
  `local_group` lists a node's ranks in `ep_group` order.
- **Collective calls.** Every rank of a group makes the same calls in the same order,
  including ranks with no tokens.
- **Forward only.** The all2alls carry no gradients.
- **GPU for RBD.** The plan is Triton. Tests and dry runs put every fake rank on one GPU.
- **One host sync per plan.** NCCL needs split sizes on the host before it can
  receive. The code is shaped to read them exactly once per call.
