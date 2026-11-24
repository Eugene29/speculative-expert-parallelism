"""Tests for expert swaps (spec_ep.swaps): rounds, seats, and the weights that move.

A random sequence of swaps, many of them sharing seats, is cut into rounds and moved
over the ranks of two nodes. Expert e's two weight tensors are filled with e and with
-e, so a seat says whose weights it holds, and the result is compared with the
sequence applied one swap at a time.

Usage:
    python -m pytest tests/test_swaps.py -v
"""
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from checks import EXPERTS_PER_RANK, GPUS_PER_NODE
from spec_ep.swaps import Mover, pack_rounds, reseat

PER_RANK = 2


def _swaps(E: int, L: int) -> torch.Tensor:
    """200 random swaps of two seats of different ranks, the same on every rank."""
    gen = torch.Generator().manual_seed(0)
    pairs = torch.randint(E, (400, 2), generator=gen)
    return pairs[pairs[:, 0] // L != pairs[:, 1] // L][:200]


def test_rounds_keep_the_order_of_swaps_that_share_a_seat() -> None:
    """Rounds are disjoint, respect per_rank, and end where the sequence ends."""
    L, E = EXPERTS_PER_RANK, EXPERTS_PER_RANK * 2 * GPUS_PER_NODE
    pairs = _swaps(E, L)
    rounds = pack_rounds(pairs, L, PER_RANK)
    assert sum(len(r) for r in rounds) == len(pairs)
    seat = torch.arange(E)
    for r in rounds:
        assert r.unique().numel() == r.numel(), "two swaps of a round share a seat"
        assert torch.bincount((r // L).flatten()).max() <= PER_RANK
        seat = reseat(seat, r)
    one_by_one = torch.arange(E)
    for pair in pairs:
        one_by_one = reseat(one_by_one, pair.view(1, 2))
    assert (seat == one_by_one).all()


def _check_mover(rank: int, init_file: Path, world: int) -> None:
    """Move every round on one rank and check each of its seats against the seat table."""
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        L, E, device = EXPERTS_PER_RANK, EXPERTS_PER_RANK * world, torch.device("cuda")
        own = torch.arange(rank * L, (rank + 1) * L, device=device, dtype=torch.float32)
        weights = [own.view(L, 1, 1).expand(L, 4, 3).contiguous(), -own.view(L, 1).repeat(1, 5)]
        mover, seat = Mover(dist.group.WORLD, device), torch.arange(E, device=device)
        for pairs in pack_rounds(_swaps(E, L).to(device), L, PER_RANK):
            mover.swap(0, weights, pairs)
            seat = reseat(seat, pairs)
        mover.wait(0)
        held = seat.argsort()[rank * L : (rank + 1) * L].float()  # the expert in each of this rank's seats
        torch.testing.assert_close(weights[0][:, 0, 0], held)
        torch.testing.assert_close(weights[1][:, 0], -held)
        torch.cuda.synchronize()
        assert all(started.elapsed_time(seated) >= 0 for started, seated in mover.times)
    finally:
        dist.destroy_process_group()


def test_mover_brings_every_expert_to_its_seat(tmp_path: Path) -> None:
    """After all rounds every rank holds the experts the seat table says it holds."""
    mp.spawn(_check_mover, args=(tmp_path / "init", 2 * GPUS_PER_NODE), nprocs=2 * GPUS_PER_NODE)
