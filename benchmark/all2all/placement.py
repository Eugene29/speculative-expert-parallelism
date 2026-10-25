"""Expert placements and their alltoall traffic, computed offline from routing logs.

A placement is an int array `slot` of length E: expert e is stored at slot[e], and
slot s lives on rank s // (E // world), as in the contiguous layout the benchmarks
use. Renumbering routing ids through `slot` therefore turns any placement into the
contiguous one.

Usage: placement.py RUN_DIR OUT_CSV (traffic table over nodes, layers, placements)
       placement.py --save RUN_DIR LAYER NODES OUT_NPZ (slots for premptive_partition.py)
"""
import sys
import numpy as np
import torch
from benchmark.all2all.premptive_partition import (
    count_groups, build_graph, split_in_half)

GPUS_PER_NODE = 4
RECORDED = 8  # experts_rank*.pt files per run


def load_tokens(run_dir, layer, world):
    """Load one layer's routing and the rank each token starts on.

    Shards each recording across world // RECORDED ranks, like premptive_partition.py.

    Returns:
        ids: [num_tokens, k] int64 expert ids.
        src: [num_tokens] rank that holds each token.
        half: [num_tokens] 0 for the first half of each rank's tokens, else 1.
    """
    shards = world // RECORDED
    ids, src, half = [], [], []
    for r in range(RECORDED):
        rec = torch.load(f"{run_dir}/experts_rank{r}.pt", map_location="cpu")[layer]
        for s, part in enumerate(rec.long().tensor_split(shards)):
            n = len(part)
            ids.append(part.numpy())
            src.append(np.full(n, r * shards + s))
            half.append(np.arange(n) >= n // 2)
    return np.concatenate(ids), np.concatenate(src), np.concatenate(half).astype(int)


def incidence(ids, E):
    """[num_tokens, E] bool matrix: token t is routed to expert e."""
    X = np.zeros((len(ids), E), dtype=bool)
    X[np.arange(len(ids))[:, None], ids] = True
    return X


# Traffic of a placement
def traffic(ids, src, slot, world, E):
    """Count the rows each dispatch moves under a placement.

    Returns:
        dict of row counts: inter-node rows of the plain alltoall ("plain") and of
        RBD stage 1 ("rbd"), the largest per-node inter-node send or receive of each
        ("plain_max", "rbd_max"), and the max/mean rows a rank receives ("imbalance").
    """
    n_nodes = world // GPUS_PER_NODE
    dst = slot[ids] // (E // world)                     # [T, k] rank
    dst_node, src_node = dst // GPUS_PER_NODE, src // GPUS_PER_NODE
    remote = dst_node != src_node[:, None]

    # Plain: every (token, expert) copy crosses separately.
    plain_send = np.bincount(np.repeat(src_node, ids.shape[1])[remote.ravel()], minlength=n_nodes)
    plain_recv = np.bincount(dst_node[remote], minlength=n_nodes)

    # RBD: one pilot per (token, remote node).
    hit = np.zeros((len(ids), n_nodes), dtype=bool)
    hit[np.arange(len(ids))[:, None], dst_node] = True
    hit[np.arange(len(ids)), src_node] = False
    rbd_send = np.bincount(src_node, weights=hit.sum(1), minlength=n_nodes)
    rbd_recv = hit.sum(0)

    recv = np.bincount(dst.ravel(), minlength=world)
    return dict(plain=plain_send.sum(), plain_max=max(plain_send.max(), plain_recv.max()),
                rbd=rbd_send.sum(), rbd_max=max(rbd_send.max(), rbd_recv.max()),
                imbalance=recv.max() / recv.mean())


# Turning a node assignment into slots
def node_to_slot(node_of, load, world, E):
    """Spread each node's experts over its ranks, heaviest expert first, onto the
    least-loaded rank with a free slot.

    Args:
        node_of: [E] node of each expert; every node must get E // n_nodes experts.
        load: [E] rows each expert receives, for balancing ranks within a node.

    Returns:
        [E] slot of each expert.
    """
    per_rank = E // world
    slot = np.empty(E, dtype=int)
    for node in range(world // GPUS_PER_NODE):
        experts = np.flatnonzero(node_of == node)
        assert len(experts) == per_rank * GPUS_PER_NODE, "nodes must be filled exactly"
        ranks_load, ranks_used = np.zeros(GPUS_PER_NODE), np.zeros(GPUS_PER_NODE, dtype=int)
        for e in experts[np.argsort(-load[experts], kind="stable")]:
            free = np.flatnonzero(ranks_used < per_rank)
            g = free[np.argmin(ranks_load[free])]
            slot[e] = (node * GPUS_PER_NODE + g) * per_rank + ranks_used[g]
            ranks_load[g] += load[e]
            ranks_used[g] += 1
    return slot


# Placements
def contiguous(E):
    """Expert e on slot e."""
    return np.arange(E)


def kl_bisection(ids, E):
    """Previous approach: Kernighan-Lin bisection of the co-activation graph, half A
    on the first half of the ranks (premptive_partition.py's mapping)."""
    groups = count_groups(torch.from_numpy(ids))
    A, B = split_in_half(build_graph(groups, E))
    order = sorted(A) + sorted(B)
    slot = np.empty(E, dtype=int)
    slot[order] = np.arange(E)
    return slot


def top_pair(ids, src, world, E):
    """Greedy top-pair placement.

    Walks expert pairs from most to least co-activated. A pair with neither expert
    placed goes to the node holding the most tokens that use both; a pair with one
    expert placed pulls the other onto that node if it has room, else onto the
    best free node by the same count. Experts never paired go to the node with the
    most tokens that use them.

    Returns:
        [E] slot of each expert.
    """
    n_nodes, cap = world // GPUS_PER_NODE, E // (world // GPUS_PER_NODE)
    X = incidence(ids, E).astype(np.float32)
    src_node = src // GPUS_PER_NODE
    co = np.stack([X[src_node == n].T @ X[src_node == n] for n in range(n_nodes)])  # [node, E, E]
    use = np.stack([X[src_node == n].sum(0) for n in range(n_nodes)])           # [node, E]

    total = co.sum(0)
    a, b = np.triu_indices(E, 1)
    order = np.argsort(-total[a, b], kind="stable")
    a, b = a[order], b[order]
    keep = total[a, b] > 0
    a, b = a[keep], b[keep]

    node_of = np.full(E, -1)
    free = np.full(n_nodes, cap)

    def best(score, need):
        """Node with the highest score among those with `need` free slots."""
        ok = free >= need
        return np.flatnonzero(ok)[np.argmax(score[ok])]

    for x, y in zip(a, b):
        px, py = node_of[x], node_of[y]
        if px >= 0 and py >= 0:
            continue
        if px < 0 and py < 0:
            if not (free >= 2).any():
                continue  # leave them for the singleton pass
            n = best(co[:, x, y], 2)
            node_of[[x, y]] = n
            free[n] -= 2
        else:
            placed, other = (x, y) if px >= 0 else (y, x)
            n = node_of[placed] if free[node_of[placed]] > 0 else best(co[:, x, y], 1)
            node_of[other] = n
            free[n] -= 1
    for e in np.flatnonzero(node_of < 0):
        n = best(use[:, e], 1)
        node_of[e] = n
        free[n] -= 1
    return node_to_slot(node_of, X.sum(0), world, E)


PLACEMENTS = {
    "contiguous": lambda ids, src, world, E: contiguous(E),
    "kl-bisection": lambda ids, src, world, E: kl_bisection(ids, E),
    "top-pair": top_pair,
}


def evaluate(run_dir, layers, nodes, E=256, placements=PLACEMENTS):
    """Fit each placement and count its traffic for every (nodes, layer).

    Fits twice: on all tokens (in-sample) and on the first half of each rank's
    tokens, then counts traffic on the second half (held-out).

    Returns:
        list of dicts, one per (nodes, layer, placement, split).
    """
    rows = []
    for n_nodes in nodes:
        world = n_nodes * GPUS_PER_NODE
        for layer in layers:
            ids, src, half = load_tokens(run_dir, layer, world)
            for name, fit in placements.items():
                for split, fit_mask, eval_mask in [("in", half >= 0, half >= 0),
                                                  ("held", half == 0, half == 1)]:
                    slot = fit(ids[fit_mask], src[fit_mask], world, E)
                    assert sorted(slot) == list(range(E)), f"{name} is not a permutation"
                    t = traffic(ids[eval_mask], src[eval_mask], slot, world, E)
                    rows.append(dict(nodes=n_nodes, layer=layer, placement=name, split=split, **t))
    return rows


def save_slots(run_dir, layer, n_nodes, out, E=256, placements=PLACEMENTS):
    """Fit every placement on all tokens of one layer and save the slots to `out`."""
    world = n_nodes * GPUS_PER_NODE
    ids, src, _ = load_tokens(run_dir, layer, world)
    np.savez(out, **{name: fit(ids, src, world, E) for name, fit in placements.items()})


def main(placements, layers):
    """CLI shared with fixed_vertex.py."""
    import pandas as pd
    if sys.argv[1] == "--save":
        run_dir, layer, n_nodes, out = sys.argv[2:6]
        save_slots(run_dir, int(layer), int(n_nodes), out, placements=placements)
        return
    df = pd.DataFrame(evaluate(sys.argv[1], layers=layers, nodes=[2, 4, 8], placements=placements))
    df.to_csv(sys.argv[2], index=False)
    print(df.groupby(["nodes", "split", "placement"])[["plain", "rbd", "rbd_max", "imbalance"]].mean())


if __name__ == "__main__":
    main(PLACEMENTS, layers=range(0, 40))
