"""RBD with same-node rows on the node's own communicator, apart from the pilots.

Experimental variant of spec_ep.rbd. There, stage 1 is one all2all over ep_group
that carries both the pilots (network) and the rows going straight to experts on
the token's own node (NVLink). Measured on 4 nodes of 4 A100s, NVLink rows inside
that multi-node all2all move at about 23 GB/s, while the same rows in an all2all
over the node's own group (stage 2) move at over 100 GB/s. So here the two kinds of
rows take separate lanes:
    network lane, over ep_group: pilots only.
    local lane, over local_group: the same-node rows. It is issued without waiting,
        so it runs while the pilots cross the network, and its rows land straight
        in the expert input buffer.
Stage 2 (pilots copied to their experts within the node) is unchanged, and so is the
plan: both lanes use spec_ep.rbd's plan and only split its stage 1 buffers.

Forward only, like spec_ep.rbd.

Usage:
    from spec_ep.rbd_two_lane import two_lane_RBD_combine_dispatch
    output = two_lane_RBD_combine_dispatch(tokens, weights, expert, route, E,
                                           gpus_per_node, local_group)
"""
from collections.abc import Callable

import torch
import torch.distributed as dist
from torch.profiler import record_function

from spec_ep.rbd import _all2all, _gather_sum, _make_plan, _Plan

__all__ = ["two_lane_RBD_combine_dispatch"]


def two_lane_RBD_combine_dispatch(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    expert: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    route: torch.Tensor,
    E: int,
    gpus_per_node: int,
    local_group: dist.ProcessGroup,
    ep_group: dist.ProcessGroup | None = None,
    pilot: str = "rail",
    plan: _Plan | None = None,
) -> torch.Tensor:
    """Dispatch tokens, run the experts, and combine their outputs, in two lanes.

    Collective over ep_group and local_group. Every rank must call it, including
    ranks with no tokens. Gives the same output as
    spec_ep.rbd.RBD_combine_dispatch; only the transport of same-node rows differs.

    Args:
        tokens: [num_tokens, H] tokens on this rank.
        weights: [num_tokens, k] combine weights, where weights[t, j] scales the
            output of expert route[t, j] for token t.
        expert: Maps [num_inputs, H] rows and their [num_inputs] expert ids to
            [num_inputs, H] outputs, in the same order.
        route: [num_tokens, k] experts each token is routed to, placed as
            spec_ep.rbd.RBD_combine_dispatch expects.
        E: Total number of experts across all ranks.
        gpus_per_node: Ranks per node. Ranks must be numbered contiguously by node.
        local_group: Process group of this rank's node, its ranks in ep_group order.
        ep_group: Process group holding the experts. None means the global group.
        pilot: RBD's pilot rule, as in spec_ep.rbd.RBD_combine_dispatch.
        plan: spec_ep.rbd's plan for this routing, made ahead of time. None makes
            it here.

    Returns:
        output: [num_tokens, H] weighted sum of each token's expert outputs, in input
            order.
    """
    if plan is None:
        with record_function("autoep/rbd_plan"):
            plan = _make_plan(route, weights, E, gpus_per_node, ep_group, pilot)
    num_tokens, H = tokens.shape
    G = gpus_per_node
    lo = dist.get_rank(group=ep_group) // G * G
    hi = lo + G

    # Split the plan's stage 1 buffers. Sent rows are ordered by destination rank and
    # received rows by source rank, so this node's rows are one block of each.
    direct_send, direct_recv = plan.send1[lo:hi], plan.recv1[lo:hi]
    pilot_send = plan.send1[:lo] + [0] * G + plan.send1[hi:]
    pilot_recv = plan.recv1[:lo] + [0] * G + plan.recv1[hi:]
    send_lo = sum(plan.send1[:lo])
    send_hi = send_lo + sum(direct_send)
    recv_lo, recv_hi = plan.direct
    num_direct = recv_hi - recv_lo

    with record_function("autoep/rbd_stage1_dispatch"):
        inputs = tokens.new_empty((num_direct + sum(plan.recv2), H))
        direct_rows = tokens[plan.send1_token[send_lo:send_hi]]
        local_lane = dist.all_to_all_single(inputs[:num_direct], direct_rows, direct_recv,
                                            direct_send, group=local_group, async_op=True)
        pilot_token = torch.cat([plan.send1_token[:send_lo], plan.send1_token[send_hi:]])
        pilots = _all2all(tokens[pilot_token], pilot_send, pilot_recv, ep_group)

    with record_function("autoep/rbd_stage2_dispatch"):
        local_lane.wait()
        # The plan numbers pilots by their row in a buffer that also holds the direct
        # block; here they have a buffer of their own.
        pilot_of = plan.send2_row - num_direct * (plan.send2_row >= recv_hi)
        _all2all(pilots[pilot_of], plan.send2, plan.recv2, local_group, out=inputs[num_direct:])

    with record_function("autoep/rbd_experts"):
        outputs = expert(inputs, plan.expert_ids).contiguous()

    # Returned rows: every pilot's sum, then the same-node outputs.
    num_pilots_sent = sum(pilot_send)
    returned = outputs.new_empty((num_pilots_sent + sum(direct_send), H))
    with record_function("autoep/rbd_stage2_combine"):
        local_lane = dist.all_to_all_single(returned[num_pilots_sent:], outputs[:num_direct],
                                            direct_send, direct_recv, group=local_group,
                                            async_op=True)
        replicas = _all2all(outputs[num_direct:], plan.recv2, plan.send2, local_group)
        sums = outputs.new_empty((sum(pilot_recv), H))
        _gather_sum(replicas, plan.merge_index, plan.merge_weight, out=sums)

    with record_function("autoep/rbd_stage1_combine"):
        _all2all(sums, pilot_recv, pilot_send, ep_group, out=returned[:num_pilots_sent])
        local_lane.wait()

    with record_function("autoep/rbd_final_merge"):
        # The plan's final_index is a row of the stage 1 send order: pilots to lower
        # nodes, the direct block, pilots to higher nodes.
        index = plan.final_index
        moved = torch.where(index < send_lo, index,
                            torch.where(index < send_hi, index - send_lo + num_pilots_sent,
                                        index - (send_hi - send_lo)))
        index = torch.where(index >= 0, moved, -1)
        return _gather_sum(returned, index, plan.final_weight,
                           out=outputs.new_empty((num_tokens, H)))
