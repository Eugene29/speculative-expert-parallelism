"""Expert swaps in the Qwen model: two-lane RBD while the experts move to a fitted placement.

spec_ep.swaps cuts a sequence of swaps into rounds and moves the weights; this file
connects it to the AutoEP layers of scripts/ds_moe.py as the mode two_lane_swaps. Every
layer has its own sequence, fit offline to a recording (benchmark/prefetch_bound.py
--placements, the "pairs" of one of its placements). When MoE layer i has finished a
forward, every rank starts the layer's next round: the swapped experts travel GPU to
GPU on a communicator of their own, under the attention that follows, and the layer
runs on the new seats in the next forward. Nothing is predicted and nothing is
discarded: after the last round the mode is two-lane RBD on a relabeled routing.

The weights really move, so the logits stay those of the model, and every later mode
of the same run times on the swapped model. Give the mode last.

SwapDispatch.measure() runs forwards until every layer's rounds are done and prints
how the forward time fell and what the transfers took.

Usage:
    # From scripts/ds_moe.py --placements FILE, for modes such as
    #   two_lane_swaps:fit=swaps1.05,per_rank=2,early=0.5
    mode = SwapDispatch(layers, gpus_per_node, local_group, swap_group, fits["swaps1.05"]["pairs"])
    layers[i].combine_dispatch = mode.for_layer(i)
"""
import statistics
from collections.abc import Callable
from functools import partial

import deepspeed.module_inject.auto_ep_layer as auto_ep_layer
import torch
import torch.distributed as dist

from spec_ep.swaps import Mover, pack_rounds, reseat
from spec_ep.two_lane import two_lane_rbd_combine_dispatch


class SwapDispatch:
    """The mode two_lane_swaps: two-lane RBD on every MoE layer, one round of swaps after each."""

    def __init__(
        self,
        layers: list[auto_ep_layer.AutoEPMoELayer],
        gpus_per_node: int,
        local_group: dist.ProcessGroup,
        swap_group: dist.ProcessGroup,
        pairs: list[torch.Tensor],
        per_rank: int = 1,
        early: float | None = None,
    ) -> None:
        """Cut every layer's swaps into rounds.

        Args:
            layers: The model's AutoEP layers, in forward order.
            gpus_per_node: Ranks per node.
            local_group: Process group of this rank's node.
            swap_group: Process group of the EP ranks that only swapped weights use.
            pairs: [num_swaps, 2] per layer, the two seats of every swap, in order.
            per_rank: Most swaps of one round a rank takes part in.
            early: Passed to two-lane RBD.
        """
        self.layers = layers
        device, L = layers[0].experts.w1.device, layers[0].num_local_experts
        self.rounds = [pack_rounds(p.to(device), L, per_rank) for p, _ in zip(pairs, layers)]
        self.seat = [torch.arange(layers[0].num_experts, device=device) for _ in layers]
        self.mover = Mover(swap_group, device)
        self.inner = partial(
            two_lane_rbd_combine_dispatch, num_experts=layers[0].num_experts,
            gpus_per_node=gpus_per_node, local_group=local_group, ep_group=layers[0].ep_group,
            early=early,
        )

    def for_layer(self, i: int) -> Callable[..., torch.Tensor]:
        """The combine_dispatch function of MoE layer i.

        Returns:
            combine_dispatch: Maps (tokens, weights, expert, route) to the layer's output.
        """
        return partial(self._dispatch, i)

    def _dispatch(
        self,
        i: int,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        expert: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        route: torch.Tensor,
    ) -> torch.Tensor:
        """Run layer i on its seats, then start its next round of swaps.

        Returns:
            output: [num_tokens, H] the layer's combined output.
        """
        self.mover.wait(i)
        output = self.inner(tokens, weights, expert, self.seat[i][route])
        if self.rounds[i]:
            pairs, experts = self.rounds[i].pop(0), self.layers[i].experts
            self.mover.swap(i, [experts.w1, experts.w2, experts.w3], pairs)
            self.seat[i] = reseat(self.seat[i], pairs)
        return output

    def measure(
        self,
        forward: Callable[[], tuple[float, torch.Tensor]],
        print0: Callable[[str], None],
        name: str,
    ) -> None:
        """Run forwards until every round is done and print what happened. Collective.

        Printed: the rounds the longest layer needed, the forward time while the
        experts moved (first, median, last), the logits after the last round against
        those before the first, and how long one round's weights took to reach their
        seats on the slowest rank, to compare with the attention they travel under.

        Args:
            forward: Runs one forward and returns its seconds and its last logits.
            print0: Prints a line on rank 0.
            name: The mode's name, to start the lines with.
        """
        device = self.seat[0].device
        _, before = forward()
        seconds = []
        while any(self.rounds):
            seconds.append(forward()[0])
        _, after = forward()
        torch.cuda.synchronize(device)
        took = torch.tensor([a.elapsed_time(b) for a, b in self.mover.times], device=device)
        dist.all_reduce(took, op=dist.ReduceOp.MAX)
        error = (after - before).abs().max() / before.abs().max()
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        same = (after.argmax(-1) == before.argmax(-1)).float().mean()
        dist.all_reduce(same)
        self.mover.times.clear()
        if not seconds:
            return
        print0(f"{name}: swaps | {len(seconds)} forwards of swaps | forward {seconds[0]:.3f} s first, "
               f"{statistics.median(seconds):.3f} median, {seconds[-1]:.3f} last | per forward "
               + " ".join(f"{s:.2f}" for s in seconds))
        print0(f"{name}: last logits after the swaps differ from those before by up to {error:.2e} "
               f"(relative), same top token on {same.item() / dist.get_world_size():.1%} of the last "
               f"tokens | a round's weights seated in {took.median():.2f} ms median, "
               f"{took.max():.2f} max, slowest rank")
