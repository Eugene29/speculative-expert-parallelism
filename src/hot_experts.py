"""Bring hot experts to the tokens that use them: a few swaps, or a few replicas.

Both assume the routing of a step is known before it runs (oracle), like
spec_ep.placement, but move far fewer experts than a full repartition:
    hot_swaps: exchanges a budget of expert pairs between nodes. Each swap is an
        exchange, so every expert still lives in exactly one slot.
    replica_layout: copies the hottest experts to every node (or every rank), next
        to the experts already there. A token routed to a replicated expert uses
        the copy on its own node, so those copies never cross the network.

Replicas mean an expert's slot depends on where the token starts, so both results
are described by a Layout: table[source rank, expert] is the slot that rank's
tokens use, and every rank holds slots_per_rank slots (its own experts, then its
replicas). Running a layer under a layout only means relabeling its routing,
    route -> layout.table[rank][route]
and passing E = world * layout.slots_per_rank to spec_ep.rbd or a plain all2all.
Replicas only make sense when experts don't change between steps, as in inference.

Usage:
    from spec_ep.hot_experts import hot_swaps, placement_layout, replica_layout
    slots, swaps = hot_swaps(route, source_rank, E, world, gpus_per_node, max_swaps=16)
    layout = replica_layout(route, source_rank, E, world, gpus_per_node, 32, slots=slots)
    route = layout.table[rank][route]
"""
from typing import NamedTuple

import torch

from spec_ep.placement import RankLoads, pilot_swap_delta, rank_loads


class Layout(NamedTuple):
    """Which slot each rank's tokens use for each expert.

    Attributes:
        table: [world, E] slot that tokens starting on each rank use for each
            expert. Slot p lives on rank p // slots_per_rank.
        slots_per_rank: Slots on every rank: its own experts, then its replicas.
        owner: [world * slots_per_rank] expert held in each slot, or -1 if empty.
    """

    table: torch.Tensor
    slots_per_rank: int
    owner: torch.Tensor


def node_demand(
    route: torch.Tensor,
    source_rank: torch.Tensor,
    E: int,
    num_groups: int,
    ranks_per_group: int,
) -> torch.Tensor:
    """Count the copies each group of ranks routes to each expert.

    Args:
        route: [num_tokens, k] experts of every token in the EP group.
        source_rank: [num_tokens] rank each token starts on.
        E: Number of experts.
        num_groups: Groups of consecutive ranks: nodes, or ranks themselves.
        ranks_per_group: Ranks in each group.

    Returns:
        demand: [num_groups, E] copies from each group's tokens to each expert.
    """
    group = (source_rank // ranks_per_group).unsqueeze(1)
    return torch.bincount((group * E + route).flatten(), minlength=num_groups * E).view(-1, E)


def hot_swaps(
    route: torch.Tensor,
    source_rank: torch.Tensor,
    E: int,
    world: int,
    gpus_per_node: int,
    max_swaps: int,
    objective: str = "pilots",
    imbalance: float = 0.05,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Exchange up to max_swaps pairs of experts between nodes, best swap first.

    Starts from the contiguous placement. A swap exchanges the two experts' slots
    and moves nothing else. Each step makes the swap that helps the objective most:
        "pilots": removes the most RBD pilots (spec_ep.placement.pilot_swap_delta).
            Needs every token's routing.
        "copies": keeps the most copies on their token's node, which is what a plain
            all2all pays for. Needs only node_demand(), a [nodes, E] histogram.
    As in partition_placement, a swap may not leave a node with more than
    (1 + imbalance) times the mean routed load, unless it lowers the worse of the
    two nodes' loads.

    Args:
        route: [num_tokens, k] experts of every token in the EP group.
        source_rank: [num_tokens] rank each token starts on.
        E: Number of experts.
        world: Ranks in the EP group.
        gpus_per_node: Ranks per node.
        max_swaps: Most swaps to make. Stops early when no swap helps.
        objective: "pilots" or "copies", as described above.
        imbalance: Allowed node load above the mean, as a fraction.

    Returns:
        slots: [E] slot of each expert.
        swaps: The (expert, expert) pairs exchanged, in order.
    """
    if objective not in ("pilots", "copies"):
        raise ValueError(f'objective must be "pilots" or "copies", got {objective!r}.')
    L, G = E // world, gpus_per_node
    num_nodes = world // G
    slots = torch.arange(E, device=route.device)
    load = torch.bincount(route.flatten(), minlength=E).float()
    cap = (1 + imbalance) * load.sum().item() / num_nodes
    demand = node_demand(route, source_rank, E, num_nodes, G).float().T  # [E, nodes]
    swaps = []
    for _ in range(max_swaps):
        node = slots // L // G
        if objective == "pilots":
            delta = pilot_swap_delta(route, source_rank, slots, L, G)
        else:
            # Copies of a that turn local if a moves to b's node, minus those local now.
            gained = demand[:, node] - demand.gather(1, node[:, None])
            delta = -(gained + gained.T)
        here = torch.zeros(num_nodes, device=load.device).index_add_(0, node, load)[node]
        moved = load[None, :] - load[:, None]  # [a, b] load a's node gains from the swap
        worst_after = torch.maximum(here[:, None] + moved, here[None, :] - moved)
        worst_before = torch.maximum(here[:, None], here[None, :])
        allowed = (node[:, None] != node[None, :]) & (worst_after <= worst_before.clamp(min=cap))
        value, index = torch.where(allowed, delta, float("inf")).flatten().min(dim=0)
        if value >= 0:
            break
        a, b = divmod(index.item(), E)
        slots = slots.clone()
        slots[a], slots[b] = slots[b].clone(), slots[a].clone()
        swaps.append((a, b))
    return slots, swaps


def placement_layout(slots: torch.Tensor, world: int) -> Layout:
    """Describe a placement with no replicas as a Layout.

    Args:
        slots: [E] slot of each expert.
        world: Ranks in the EP group.

    Returns:
        layout: The same slot for every source rank.
    """
    E = slots.numel()
    owner = torch.empty_like(slots)
    owner[slots] = torch.arange(E, device=slots.device)
    return Layout(slots.expand(world, E).contiguous(), E // world, owner)


def replica_layout(
    route: torch.Tensor,
    source_rank: torch.Tensor,
    E: int,
    world: int,
    gpus_per_node: int,
    num_replicas: int,
    scope: str = "node",
    choose: str = "global",
    slots: torch.Tensor | None = None,
) -> Layout:
    """Replicate the hottest experts on every node, or on every rank.

    Every expert keeps its own slot. With scope "node", each node also holds one
    copy of num_replicas experts it doesn't own, dealt round-robin over its ranks
    hottest first, so each rank gains ceil(num_replicas / gpus_per_node) slots. With
    scope "rank", every rank holds its own copy of num_replicas experts it doesn't
    own. A token routed to an expert that its node (or rank) holds a copy of uses
    that copy.

    Which experts are replicated:
        "global": the num_replicas experts with the most routed copies overall, the
            same list everywhere, as if broadcast. A node or rank skips the ones it
            owns, leaving those slots empty.
        "demand": for each node or rank, the num_replicas experts it doesn't own that
            its own tokens route the most copies to.

    Args:
        route: [num_tokens, k] experts of every token in the EP group.
        source_rank: [num_tokens] rank each token starts on.
        E: Number of experts.
        world: Ranks in the EP group.
        gpus_per_node: Ranks per node.
        num_replicas: Experts replicated per node or rank.
        scope: "node" or "rank", as described above.
        choose: "global" or "demand", as described above.
        slots: [E] slot of each expert before replication. None means contiguous.

    Returns:
        layout: Slot table with the replicas' slots after each rank's own experts.
    """
    if scope not in ("node", "rank"):
        raise ValueError(f'scope must be "node" or "rank", got {scope!r}.')
    if choose not in ("global", "demand"):
        raise ValueError(f'choose must be "global" or "demand", got {choose!r}.')
    L, G = E // world, gpus_per_node
    device = route.device
    if slots is None:
        slots = torch.arange(E, device=device)
    span = G if scope == "node" else 1  # ranks that share one set of replicas
    extra = -(-num_replicas // span)
    per_rank = L + extra
    home = slots // L * per_rank + slots % L
    table = home.repeat(world, 1)
    owner = torch.full((world * per_rank,), -1, dtype=torch.long, device=device)
    owner[home] = torch.arange(E, device=device)
    if num_replicas == 0:
        return Layout(table, per_rank, owner)

    num_groups = world // span
    owned = (slots // L // span)[None, :] == torch.arange(num_groups, device=device)[:, None]
    if choose == "global":
        score = torch.bincount(route.flatten(), minlength=E).float().expand(num_groups, E)
    else:
        score = node_demand(route, source_rank, E, num_groups, span).float()
    hottest = score.masked_fill(owned, -1.0) if choose == "demand" else score
    picked = hottest.topk(num_replicas, dim=1).indices  # [groups, R], hottest first
    order = torch.arange(num_replicas, device=device)
    for g in range(num_groups):
        rank = g * span + order % span
        slot = rank * per_rank + L + order // span
        keep = ~owned[g, picked[g]]
        owner[slot[keep]] = picked[g][keep]
        table[g * span:(g + 1) * span, picked[g][keep]] = slot[keep]
    return Layout(table, per_rank, owner)


def layout_route(route: torch.Tensor, source_rank: torch.Tensor, layout: Layout) -> torch.Tensor:
    """Relabel every token's experts with the slots its rank uses.

    Args:
        route: [num_tokens, k] experts of every token in the EP group.
        source_rank: [num_tokens] rank each token starts on.
        layout: From placement_layout() or replica_layout().

    Returns:
        placed: [num_tokens, k] slot of each copy.
    """
    return layout.table[source_rank[:, None], route]


def layout_loads(
    route: torch.Tensor,
    source_rank: torch.Tensor,
    layout: Layout,
    gpus_per_node: int,
    rbd: bool = True,
    pilot: str = "rail",
) -> RankLoads:
    """Count the rows each rank sends and receives under a layout.

    Args:
        route: [num_tokens, k] experts of every token in the EP group.
        source_rank: [num_tokens] rank each token starts on.
        layout: From placement_layout() or replica_layout().
        gpus_per_node: Ranks per node.
        rbd: Count RBD's traffic if True, plain all2all's if False.
        pilot: RBD's pilot rule, as in spec_ep.rbd.RBD_combine_dispatch.

    Returns:
        loads: Rows per rank, each field [1, world], as spec_ep.placement.rank_loads.
    """
    placed = layout_route(route, source_rank, layout)
    identity = torch.arange(layout.owner.numel(), device=route.device)[None]
    return rank_loads(placed, source_rank, identity, layout.slots_per_rank, gpus_per_node,
                      rbd, pilot)
