"""Tests for hot-expert swaps and replicas (spec_ep.hot_experts).

The layout tests run on the CPU in one process, on skewed random routing for 3 nodes
of 4 ranks. The last test spawns one process per rank over gloo and runs RBD under
replica layouts, with experts that scale rows by 1 + the expert they hold a copy of,
so a token sent to a slot holding the wrong expert changes the output.

Usage:
    python -m pytest tests/test_hot_experts.py -v
"""
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from spec_ep.hot_experts import (hot_swaps, layout_loads, layout_route, placement_layout,
                                 replica_layout)
from spec_ep.rbd import RBD_combine_dispatch

WORLD = 12
GPUS_PER_NODE = 4
EXPERTS_PER_RANK = 4
E = WORLD * EXPERTS_PER_RANK
NUM_TOKENS = 16
HIDDEN = 4
TOP_K = 4


def _routing(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Skewed random routing of every rank: low expert ids are the popular ones.

    Returns:
        route: [WORLD * NUM_TOKENS, TOP_K] experts of every token, rank by rank.
        source_rank: [WORLD * NUM_TOKENS] rank each token starts on.
    """
    gen = torch.Generator().manual_seed(seed)
    score = torch.rand(WORLD * NUM_TOKENS, E, generator=gen) / (1 + torch.arange(E)) ** 0.5
    source_rank = torch.arange(WORLD).repeat_interleave(NUM_TOKENS)
    return score.topk(TOP_K, dim=-1).indices, source_rank


def _net_rows(route: torch.Tensor, source_rank: torch.Tensor, layout, rbd: bool) -> int:
    return layout_loads(route, source_rank, layout, GPUS_PER_NODE, rbd).net_out.sum().item()


@pytest.mark.smoke
@pytest.mark.parametrize("objective", ["pilots", "copies"])
def test_hot_swaps_exchange_experts_and_cut_traffic(objective: str) -> None:
    """Swaps keep one slot per expert, respect the budget and cut their objective."""
    route, source_rank = _routing()
    contiguous = placement_layout(torch.arange(E), WORLD)
    slots, swaps = hot_swaps(route, source_rank, E, WORLD, GPUS_PER_NODE, max_swaps=5,
                             objective=objective)
    assert sorted(slots.tolist()) == list(range(E))
    assert 0 < len(swaps) <= 5
    assert (slots != torch.arange(E)).sum().item() <= 2 * len(swaps)
    rbd = objective == "pilots"
    assert (_net_rows(route, source_rank, placement_layout(slots, WORLD), rbd)
            < _net_rows(route, source_rank, contiguous, rbd))


@pytest.mark.smoke
@pytest.mark.parametrize("scope", ["node", "rank"])
@pytest.mark.parametrize("choose", ["global", "demand"])
def test_replicas_sit_next_to_the_tokens_that_use_them(scope: str, choose: str) -> None:
    """Every slot a rank uses holds the right expert, on its own node if a replica."""
    route, source_rank = _routing()
    num_replicas = 6
    layout = replica_layout(route, source_rank, E, WORLD, GPUS_PER_NODE, num_replicas, scope,
                            choose)
    span = GPUS_PER_NODE if scope == "node" else 1
    assert layout.slots_per_rank == EXPERTS_PER_RANK + -(-num_replicas // span)
    experts = torch.arange(E)
    assert torch.equal(layout.owner[layout.table], experts.expand(WORLD, E))

    slot_rank = layout.table // layout.slots_per_rank
    home_rank = experts // EXPERTS_PER_RANK
    replica = slot_rank != home_rank
    rank = torch.arange(WORLD)[:, None]
    assert torch.equal((slot_rank // span)[replica], (rank // span).expand(WORLD, E)[replica])
    assert replica.sum(dim=1).max().item() <= num_replicas
    # Replicas only ever remove inter-node rows.
    contiguous = placement_layout(experts, WORLD)
    for rbd in (True, False):
        assert (_net_rows(route, source_rank, layout, rbd)
                <= _net_rows(route, source_rank, contiguous, rbd))


def test_replicating_every_expert_on_every_node_leaves_no_network_rows() -> None:
    """With all other nodes' experts replicated by demand, nothing crosses nodes."""
    route, source_rank = _routing()
    layout = replica_layout(route, source_rank, E, WORLD, GPUS_PER_NODE,
                            E - GPUS_PER_NODE * EXPERTS_PER_RANK, choose="demand")
    assert _net_rows(route, source_rank, layout, rbd=True) == 0
    assert _net_rows(route, source_rank, layout, rbd=False) == 0


def _check_rbd_under_layouts(rank: int, init_file: Path) -> None:
    """Run RBD on one rank under swap and replica layouts and check its output.

    Args:
        rank: Rank of this process.
        init_file: Shared file the ranks use to find each other.
    """
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        local_group, _ = dist.new_subgroups(group_size=GPUS_PER_NODE)
        all_routes, source_rank = _routing()
        route = all_routes[source_rank == rank]
        gen = torch.Generator().manual_seed(rank)
        tokens = torch.randn(NUM_TOKENS, HIDDEN, generator=gen, dtype=torch.float64)
        weights = torch.rand(route.shape, generator=gen)
        expected = tokens * (weights.double() * (1.0 + route.double())).sum(1, keepdim=True)

        slots, _ = hot_swaps(all_routes, source_rank, E, WORLD, GPUS_PER_NODE, max_swaps=4)
        layouts = {"swaps": placement_layout(slots, WORLD)}
        for scope in ("node", "rank"):
            for choose in ("global", "demand"):
                layouts[f"{scope} {choose}"] = replica_layout(
                    all_routes, source_rank, E, WORLD, GPUS_PER_NODE, 6, scope, choose, slots)
        for name, layout in layouts.items():
            by_owner = lambda rows, ids: rows * (1.0 + layout.owner[ids].double()).unsqueeze(-1)
            placed = layout_route(route, torch.full((NUM_TOKENS,), rank), layout)
            output = RBD_combine_dispatch(tokens, weights, by_owner, placed,
                                          WORLD * layout.slots_per_rank, GPUS_PER_NODE,
                                          local_group)
            torch.testing.assert_close(output, expected,
                                       msg=lambda m: f"rank={rank} layout={name}: {m}")
    finally:
        dist.destroy_process_group()


@pytest.mark.smoke
def test_rbd_under_layouts_matches_local_reference(tmp_path: Path) -> None:
    """Spawn one process per rank and run _check_rbd_under_layouts on each."""
    mp.spawn(_check_rbd_under_layouts, args=(tmp_path / "init",), nprocs=WORLD)
