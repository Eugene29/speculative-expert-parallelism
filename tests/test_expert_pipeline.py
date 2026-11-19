"""Integration tests for pipelined dispatch and combine (spec_ep.expert_pipeline).

Spawns one CPU process per rank over gloo, 2 nodes of 4 ranks, and runs both
pipelined versions end to end for several degrees and routings. Each expert scales
its rows by 1 + expert id, so a row sent to the wrong expert, returned to the wrong
token or given the wrong weight changes the output. Everything runs in float64, so
the match is exact up to rounding.

Usage:
    python -m pytest tests/test_expert_pipeline.py -v
"""
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from spec_ep.expert_pipeline import (make_plans, pipelined_plain_combine_dispatch,
                                     pipelined_RBD_combine_dispatch)

WORLD = 8
GPUS_PER_NODE = 4
EXPERTS_PER_RANK = 4
NUM_TOKENS = 16
HIDDEN = 4
TOP_K = 4
# 3 and 5 don't divide the tokens, and 5 leaves some (source, destination) blocks empty.
DEGREES = [1, 2, 3, 5]


def _scale_by_expert(rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
    return rows * (1.0 + expert_ids.double()).unsqueeze(-1)


def _check_pipeline(rank: int, init_file: Path) -> None:
    """Run both pipelined versions on one rank and check their outputs.

    Covers every degree in DEGREES, random top-k routing with and without a rank
    that has no tokens, and for RBD both plans made inside the call and plans passed
    in from make_plans().

    Args:
        rank: Rank of this process.
        init_file: Shared file the ranks use to find each other.
    """
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        local_group, _ = dist.new_subgroups(group_size=GPUS_PER_NODE)
        E = EXPERTS_PER_RANK * WORLD
        for degree in DEGREES:
            for empty_rank in (False, True):
                gen = torch.Generator().manual_seed(100 * rank + degree)
                route = torch.rand(NUM_TOKENS, E, generator=gen).topk(TOP_K, dim=-1).indices
                if empty_rank and rank == 1:
                    route = route[:0]
                tokens = torch.randn(route.shape[0], HIDDEN, generator=gen, dtype=torch.float64)
                weights = torch.rand(route.shape, generator=gen)
                expected = tokens * (weights.double() * (1.0 + route.double())).sum(1, keepdim=True)
                plans = make_plans(route, weights, E, GPUS_PER_NODE, degree)
                outputs = {
                    "plain": pipelined_plain_combine_dispatch(
                        tokens, weights, _scale_by_expert, route, E, degree),
                    "rbd": pipelined_RBD_combine_dispatch(
                        tokens, weights, _scale_by_expert, route, E, GPUS_PER_NODE, local_group,
                        degree),
                    "rbd planned": pipelined_RBD_combine_dispatch(
                        tokens, weights, _scale_by_expert, route, E, GPUS_PER_NODE, local_group,
                        degree, plans=plans),
                }
                for name, output in outputs.items():
                    torch.testing.assert_close(
                        output, expected,
                        msg=lambda m: f"rank={rank} {name} degree={degree} "
                                      f"empty_rank={empty_rank}: {m}")
    finally:
        dist.destroy_process_group()


@pytest.mark.smoke
def test_pipelined_matches_local_reference(tmp_path: Path) -> None:
    """Spawn one process per rank and run _check_pipeline on each."""
    mp.spawn(_check_pipeline, args=(tmp_path / "init",), nprocs=WORLD)
