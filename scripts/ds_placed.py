"""Two-lane RBD in the Qwen model under another placement of the experts. Timing only.

Swapping experts between ranks changes where every token's copies go, and so how many
pilots RBD sends. This file answers what a placement is worth in the forward before
anything moves weights: the mode two_lane_placed runs every MoE layer on the recorded
routing of this batch, relabeled by a placement fit offline to that recording
(benchmark/prefetch_bound.py --placements). It is the oracle: no placement learned
from earlier batches can know this batch better.

The weights stay where they are, so an expert runs rows meant for another and the
logits mean nothing. The rows per rank and per expert, and with them every transfer
and every GEMM, are those of a model whose experts had really moved.

A placement is a seat per expert and layer: the id that serves it, rank * L + place on
that rank. seat=contiguous is the model's own placement on the recorded routing, which
must time like two_lane.

Usage:
    # From scripts/ds_moe.py --placements FILE, for modes such as
    #   two_lane_placed:seat=contiguous,early=0.5
    #   two_lane_placed:seat=swaps1.05,early=0.5
    mode = PlacedDispatch(layers, gpus_per_node, local_group, routing, seats["swaps1.05"])
    layers[i].combine_dispatch = mode.for_layer(i)
"""
from collections.abc import Callable
from functools import partial

import deepspeed.module_inject.auto_ep_layer as auto_ep_layer
import torch
import torch.distributed as dist

from spec_ep.two_lane import two_lane_rbd_combine_dispatch


class PlacedDispatch:
    """The mode two_lane_placed: two-lane RBD on recorded routing relabeled by a placement."""

    def __init__(
        self,
        layers: list[auto_ep_layer.AutoEPMoELayer],
        gpus_per_node: int,
        local_group: dist.ProcessGroup,
        routing: torch.Tensor,
        seat: torch.Tensor | None = None,
        early: float | None = None,
    ) -> None:
        """Relabel the recording once.

        Args:
            layers: The model's AutoEP layers, in forward order.
            gpus_per_node: Ranks per node.
            local_group: Process group of this rank's node.
            routing: [num_layers, num_tokens, k] recorded experts of this rank's tokens.
            seat: [num_layers, E] id that serves each expert. None keeps every expert
                where it is.
            early: Passed to two-lane RBD.
        """
        routing = routing.long().to(layers[0].experts.w1.device)
        self.route = routing if seat is None else torch.stack(
            [s.to(routing.device)[r] for s, r in zip(seat, routing)]
        )
        self.inner = partial(
            two_lane_rbd_combine_dispatch, num_experts=layers[0].num_experts,
            gpus_per_node=gpus_per_node, local_group=local_group, ep_group=layers[0].ep_group,
            early=early,
        )

    def for_layer(self, i: int) -> Callable[..., torch.Tensor]:
        """The combine_dispatch function of MoE layer i, which ignores the live routing.

        Returns:
            combine_dispatch: Maps (tokens, weights, expert, route) to the layer's output.
        """
        return lambda tokens, weights, expert, route: self.inner(tokens, weights, expert, self.route[i])
