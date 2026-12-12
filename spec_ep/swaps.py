"""Expert swaps: ranks exchange experts for good, so the placement drifts to one with fewer pilots.

RBD sends a pilot for every (token, other node its experts are on). Which experts
share a node is an accident of their ids. Swapping two experts of different nodes
changes the pilots of every token routed to either, and a sequence of such swaps
leads to a placement in which experts that fire together live together. A swap costs
no memory: two ranks exchange one expert each, in place.

A seat is a rank's place for one expert: rank * L + place. `seat [E]` gives every
expert's seat, and starts as the expert's own id. A layer runs RBD unchanged on
seat[route], and its expert function finds seat s's weights in row s % L of its rank.

A swap is a pair of seats whose experts change places. The swaps of a layer come as a
sequence, from a search over recorded routing (benchmark/prefetch_bound.py
--placements). Three steps, each one function or class here:

    1. pack_rounds(): cut the sequence into rounds a rank takes part in at most
       per_rank times each, small enough to travel while the network is idle.
    2. Mover.swap(): move one round's weights GPU to GPU, on a stream and a
       communicator of their own. Call it when the layer has finished: the weights
       then travel under the attention that follows, and the layer needs them only
       in the next forward. Mover.wait() makes a stream wait for them.
    3. reseat(): the seats after a round.

Usage:
    from spec_ep.swaps import Mover, pack_rounds, reseat
    rounds = pack_rounds(pairs, L, per_rank=1)
    mover.swap(layer, own_weights, rounds[0])          # after the layer's dispatch
    seat = reseat(seat, rounds[0])
    mover.wait(layer)                                  # before its next one
    output = rbd_combine_dispatch(tokens, weights, expert, seat[route], ...)
    python -m pytest tests/test_swaps.py -v
"""
from collections import Counter

import torch
import torch.distributed as dist

from spec_ep.phase_clock import in_flight

__all__ = ["pack_rounds", "reseat", "Mover"]


def pack_rounds(pairs: torch.Tensor, experts_per_rank: int, per_rank: int = 1) -> list[torch.Tensor]:
    """Cut a sequence of swaps into rounds of swaps that can happen at once.

    A round's swaps share no seat, and no rank takes part in more than per_rank of
    them. Two swaps that share a seat keep their order: the later one waits for a
    later round. Swaps that share none commute, so a round may take a swap from
    further down the sequence.

    Args:
        pairs: [num_swaps, 2] the two seats of every swap, in order.
        experts_per_rank: Seats per rank, L.
        per_rank: Most swaps of one round a rank takes part in.

    Returns:
        rounds: [swaps of the round, 2] seat pairs per round, in order.
    """
    rounds, left = [], pairs.tolist()
    while left:
        busy, touched, taken, rest = Counter(), set(), [], []
        for a, b in left:
            ranks = {a // experts_per_rank, b // experts_per_rank}
            if a in touched or b in touched or any(busy[r] >= per_rank for r in ranks):
                rest.append((a, b))
            else:
                taken.append((a, b))
                busy.update(ranks)
            touched.update((a, b))
        rounds.append(torch.tensor(taken, device=pairs.device))
        left = rest
    return rounds


def reseat(seat: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """Exchange the experts of every pair of seats. The pairs must share no seat.

    Returns:
        seat: [E] seat of each expert after the swaps.
    """
    expert_in = seat.argsort()
    first, second = expert_in[pairs[:, 0]], expert_in[pairs[:, 1]]
    seat = seat.clone()
    seat[first], seat[second] = pairs[:, 1], pairs[:, 0]
    return seat


class Mover:
    """Moves swapped experts' weights between the ranks, under whatever the main stream does.

    swap() returns at once. The transfer runs on the mover's stream and communicator,
    and starts only after the work queued so far, which may still read the weights.
    The arrivals land in a staging buffer and are copied over the seats they are for
    once every rank's old rows have left.

    `times` holds two CUDA events per swap(): when the transfer started and when the
    weights were in their seats.
    """

    def __init__(self, group: dist.ProcessGroup, device: torch.device) -> None:
        """Set the mover up.

        Args:
            group: Process group holding the experts, used for nothing else, so a
                transfer does not queue behind a layer's all2alls.
            device: The GPU of this rank.
        """
        self.group, self.stream = group, torch.cuda.Stream(device)
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.seated: dict[int, torch.cuda.Event] = {}
        self._rows: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.times: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def swap(self, key: int, weights: list[torch.Tensor], pairs: torch.Tensor) -> None:
        """Start one round of swaps of one layer's experts. Collective over group.

        Every rank calls it with the same pairs. A rank sends the experts of its
        seats in the pairs to the ranks of their partner seats and takes theirs.

        Args:
            key: Names the weights, such as the layer's index, for wait().
            weights: This rank's experts, one [L, ...] tensor per weight tensor.
                Changed in place.
            pairs: [swaps, 2] seat pairs of one round of pack_rounds().
        """
        L = weights[0].shape[0]
        # A move takes the expert of seat `source` to seat `to`. Both lists are in
        # the order of the other side's rank, which is the order an all2all delivers.
        source, to = torch.cat([pairs, pairs.flip(1)]).unbind(1)
        leaving = (source // L == self.rank).nonzero().flatten()
        leaving = leaving[(to[leaving] // L).argsort(stable=True)]
        arriving = (to // L == self.rank).nonzero().flatten()
        arriving = arriving[(source[arriving] // L).argsort(stable=True)]
        send = torch.bincount(to[leaving] // L, minlength=self.world).tolist()
        recv = torch.bincount(source[arriving] // L, minlength=self.world).tolist()
        # The mover's stream reads these long after this call returns, and the main
        # stream would reuse their memory once they were freed. Kept until the next
        # swap of the same weights.
        rows_out, rows_in = self._rows[key] = (source[leaving] % L, to[arriving] % L)

        free, started, seated = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        free.record()  # everything queued so far may still read these weights
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(free)
            started.record()
            # NCCL reads these after swap() returns. Their memory belongs to this stream, so
            # only work queued behind the transfers can reuse it.
            self._sending = [w[rows_out] for w in weights]
            self._staging = [w.new_empty((arriving.numel(), *w.shape[1:])) for w in weights]
        for rows, staging in zip(self._sending, self._staging):
            # One block per transfer: the event clock leaves another stream current.
            with torch.cuda.stream(self.stream):
                work = dist.all_to_all_single(staging, rows, recv, send, group=self.group, async_op=True)
                work.wait()  # only makes the mover's stream wait for the transfer
                in_flight("inter", work)
        with torch.cuda.stream(self.stream):
            for w, staging in zip(weights, self._staging):
                w.index_copy_(0, rows_in, staging)
            seated.record()
        self.seated[key] = seated
        self.times.append((started, seated))

    def wait(self, key: int) -> None:
        """Make the current stream wait until the last swap() of these weights is in its seats."""
        if key in self.seated:
            torch.cuda.current_stream().wait_event(self.seated.pop(key))
