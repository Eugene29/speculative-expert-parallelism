"""Token-location-aware placements that optimize the real inter-node objective.

Where the tokens start is folded in as fixed vertices: node n gets a terminal vertex
pinned to part n, and each token becomes a hyperedge over its experts plus its
node's terminal. A token's (lambda - 1), the number of parts it spans minus one, is
then exactly the number of remote nodes it needs, i.e. its RBD stage-1 inter-node
rows. For the plain alltoall the objective is linear in the placement (cost of
expert e on node n = tokens using e that are not on n), so a min-cost assignment
solves it exactly.

Usage: as placement.py, with these placements added. Needs the kahypar package and
KAHYPAR_INI pointing at KaHyPar's config/km1_kKaHyPar_sea20.ini.
"""
import os
import numpy as np
from scipy.optimize import linear_sum_assignment
from benchmark.all2all.placement import (
    GPUS_PER_NODE, PLACEMENTS, incidence, node_to_slot, main)


def nets(ids, src_node):
    """Collapse tokens with the same expert set and node into weighted nets.

    Returns:
        pins: [num_nets, k] expert ids. node: [num_nets] node. weight: [num_nets] tokens.
    """
    key = np.concatenate([np.sort(ids, 1), src_node[:, None]], 1)
    uniq, weight = np.unique(key, axis=0, return_counts=True)
    return uniq[:, :-1], uniq[:, -1], weight


def location_assign(ids, src, world, E):
    """Min-cost assignment of experts to node slots; exact minimum of plain-alltoall
    inter-node rows. Ignores co-activation."""
    n_nodes, cap = world // GPUS_PER_NODE, E // (world // GPUS_PER_NODE)
    X = incidence(ids, E)
    src_node = src // GPUS_PER_NODE
    use = np.stack([X[src_node == n].sum(0) for n in range(n_nodes)])  # [node, E]
    cost = X.sum(0)[:, None] - use.T                                   # [E, node]
    _, col = linear_sum_assignment(np.repeat(cost, cap, axis=1))
    return node_to_slot(col // cap, X.sum(0), world, E)


def refine(node_of, pins, node, weight, n_nodes, E, seed=0):
    """Swap pairs of experts across nodes while RBD stage-1 inter-node rows drop.

    Each pass tries, for every expert, all experts on other nodes and applies the
    best improving swap. Stops after a pass with no improvement.

    Returns:
        [E] improved node of each expert.
    """
    node_of = node_of.copy()
    M = np.zeros((len(pins), n_nodes), dtype=np.int32)  # pins of each net per node
    np.add.at(M, (np.arange(len(pins))[:, None], node_of[pins]), 1)
    nets_of = [np.flatnonzero((pins == e).any(1)) for e in range(E)]
    mark = np.zeros(len(pins), dtype=bool)
    rng = np.random.default_rng(seed)

    def gain(e, f):
        """Rows saved by swapping e and f (nets holding both don't change)."""
        a, b = node_of[e], node_of[f]
        mark[nets_of[e]] = True
        only_f = nets_of[f][~mark[nets_of[f]]]
        mark[nets_of[e]] = False
        mark[nets_of[f]] = True
        only_e = nets_of[e][~mark[nets_of[e]]]
        mark[nets_of[f]] = False
        # e leaves a for b; f leaves b for a. A net pays for every remote node it touches.
        d = weight[only_e] @ (((node[only_e] != a) & (M[only_e, a] == 1)).astype(int)
                              - ((node[only_e] != b) & (M[only_e, b] == 0)))
        d += weight[only_f] @ (((node[only_f] != b) & (M[only_f, b] == 1)).astype(int)
                               - ((node[only_f] != a) & (M[only_f, a] == 0)))
        return d

    improved = True
    while improved:
        improved = False
        for e in rng.permutation(E):
            others = np.flatnonzero(node_of != node_of[e])
            gains = np.array([gain(e, f) for f in others])
            if gains.max() <= 0:
                continue
            f = others[gains.argmax()]
            a, b = node_of[e], node_of[f]
            M[nets_of[e], a] -= 1; M[nets_of[e], b] += 1
            M[nets_of[f], b] -= 1; M[nets_of[f], a] += 1
            node_of[e], node_of[f] = b, a
            improved = True
    return node_of


def hypergraph(ids, src, world, E, fixed=True, seed=0):
    """k-way hypergraph partition (KaHyPar, connectivity objective), then refine().

    Args:
        fixed: Add the per-node terminals pinned to their part. Without them the
            partition only sees co-activation and part p is simply put on node p.

    Returns:
        [E] slot of each expert.
    """
    import kahypar
    n_nodes, cap = world // GPUS_PER_NODE, E // (world // GPUS_PER_NODE)
    src_node = src // GPUS_PER_NODE
    pins, node, weight = nets(ids, src_node)
    edges = np.concatenate([pins, E + node[:, None]], 1) if fixed else pins
    n_vertices = E + n_nodes if fixed else E

    k = edges.shape[1]
    hg = kahypar.Hypergraph(n_vertices, len(edges), list(range(0, len(edges) * k + 1, k)),
                            edges.ravel().tolist(), n_nodes, weight.tolist(), [1] * n_vertices)
    if fixed:
        for n in range(n_nodes):
            hg.fixNodeToBlock(E + n, n)
    ctx = kahypar.Context()
    ctx.loadINIconfiguration(os.environ["KAHYPAR_INI"])
    ctx.setK(n_nodes)
    ctx.setCustomTargetBlockWeights([cap + fixed] * n_nodes)
    ctx.setEpsilon(0.0)
    ctx.setSeed(seed)
    ctx.suppressOutput(True)
    kahypar.partition(hg, ctx)
    node_of = np.array([hg.blockID(v) for v in range(E)])
    assert (np.bincount(node_of, minlength=n_nodes) == cap).all(), "KaHyPar broke balance"
    if fixed:
        node_of = refine(node_of, pins, node, weight, n_nodes, E, seed)
    return node_to_slot(node_of, incidence(ids, E).sum(0), world, E)


PLACEMENTS = {
    **PLACEMENTS,
    "hypergraph-kway": lambda ids, src, world, E: hypergraph(ids, src, world, E, fixed=False),
    "location-assign": location_assign,
    "fixed-vertex": hypergraph,
}


if __name__ == "__main__":
    main(PLACEMENTS, layers=range(0, 40, 4))
