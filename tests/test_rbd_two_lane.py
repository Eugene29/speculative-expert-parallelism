"""Integration tests for two-lane RBD (spec_ep.rbd_two_lane).

Spawns one CPU process per rank over gloo and runs two_lane_RBD_combine_dispatch end
to end, for 1, 2 and 3 nodes of 4 ranks, every pilot rule and several routings. Each
expert scales its rows by 1 + expert id, so a row sent to the wrong expert, returned
to the wrong token or given the wrong weight changes the output. Everything runs in
float64, so the match is exact up to rounding.

Usage:
    python -m pytest tests/test_rbd_two_lane.py -m smoke   # 2 nodes only
    python -m pytest tests/test_rbd_two_lane.py -v
"""
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from spec_ep.rbd import _make_plan
from spec_ep.rbd_two_lane import two_lane_RBD_combine_dispatch

GPUS_PER_NODE = 4
EXPERTS_PER_RANK = 4
NUM_TOKENS = 16
HIDDEN = 4
TOP_K = 4
PILOTS = ["rail", "first", "most", "even"]
ROUTINGS = ["random", "same_node", "next_node", "empty_rank"]


def _make_route(name: str, gen: torch.Generator, rank: int, world: int) -> torch.Tensor:
    """[num_tokens, k] experts per token for one of ROUTINGS."""
    E = EXPERTS_PER_RANK * world
    per_node = GPUS_PER_NODE * EXPERTS_PER_RANK
    if name in ("same_node", "next_node"):
        # Only direct rows, or only pilots.
        node = (rank // GPUS_PER_NODE + (name == "next_node")) % (world // GPUS_PER_NODE)
        return node * per_node + torch.rand(NUM_TOKENS, per_node, generator=gen).topk(TOP_K).indices
    route = torch.rand(NUM_TOKENS, E, generator=gen).topk(TOP_K, dim=-1).indices
    return route[:0] if name == "empty_rank" and rank == 1 else route


def _scale_by_expert(rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
    return rows * (1.0 + expert_ids.double()).unsqueeze(-1)


def _check_two_lane(rank: int, init_file: Path, world: int) -> None:
    """Run two-lane RBD on one rank for every pilot rule and routing, and check it.

    Each case runs twice: with the plan made inside the call, and with a plan made
    ahead of time and passed in.

    Args:
        rank: Rank of this process.
        init_file: Shared file the ranks use to find each other.
        world: Number of ranks.
    """
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        local_group, _ = dist.new_subgroups(group_size=GPUS_PER_NODE)
        E = EXPERTS_PER_RANK * world
        for p, pilot in enumerate(PILOTS):
            for r, name in enumerate(ROUTINGS):
                gen = torch.Generator().manual_seed(1000 * rank + 10 * p + r)
                route = _make_route(name, gen, rank, world)
                tokens = torch.randn(route.shape[0], HIDDEN, generator=gen, dtype=torch.float64)
                weights = torch.rand(route.shape, generator=gen)
                expected = tokens * (weights.double() * (1.0 + route.double())).sum(1, keepdim=True)
                plan = _make_plan(route, weights, E, GPUS_PER_NODE, pilot=pilot)
                for given in (None, plan):
                    output = two_lane_RBD_combine_dispatch(
                        tokens, weights, _scale_by_expert, route, E, GPUS_PER_NODE, local_group,
                        pilot=pilot, plan=given)
                    torch.testing.assert_close(
                        output, expected,
                        msg=lambda m: f"rank={rank} pilot={pilot} routing={name} "
                                      f"planned={given is not None}: {m}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [pytest.param(8, id="2_nodes", marks=pytest.mark.smoke),
                                   pytest.param(4, id="1_node"), pytest.param(12, id="3_nodes")])
def test_two_lane_matches_local_reference(tmp_path: Path, world: int) -> None:
    """Spawn one process per rank and run _check_two_lane on each."""
    mp.spawn(_check_two_lane, args=(tmp_path / "init", world), nprocs=world)
