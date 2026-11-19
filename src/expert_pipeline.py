"""Overlap expert communication with expert compute by pipelining a layer in chunks.

Follows Tutel's adaptive pipelining (arXiv 2206.03382). A layer's
dispatch -> experts -> combine is split into `degree` chunks. Every chunk's dispatch
all2all is issued up front without waiting, and the all2alls run one after another
on NCCL's stream. As soon as a chunk's rows arrive, its experts run on the compute
stream, while the next chunk's dispatch is still in flight; its combine all2all is
then issued without waiting and overlaps the next chunk's experts.

Two versions:
    pipelined_plain_combine_dispatch: one row per (token, expert), as
        benchmark.all2all.rbd_vs_plain.plain_combine_dispatch sends. The layer is
        planned once and each (source, destination) block of rows is cut into
        `degree` parts, so the receivers can work out every chunk's sizes without
        another exchange.
    pipelined_RBD_combine_dispatch: spec_ep.rbd's two stages. The tokens are cut
        into `degree` slices and each slice gets its own plan, dispatch and combine.
        The inter-node stage 1 all2alls are the ones issued ahead; a slice's
        node-local stage 2 and experts run under the next slice's stage 1. All
        slices are planned in one exchange (spec_ep.rbd._make_plans), so planning
        costs what it does unpipelined.

Both are forward only, like spec_ep.rbd.

Usage:
    from spec_ep.expert_pipeline import pipelined_RBD_combine_dispatch
    output = pipelined_RBD_combine_dispatch(tokens, weights, expert, route, E,
                                            gpus_per_node, local_group, degree=2)
"""
from collections.abc import Callable

import torch
import torch.distributed as dist
from torch.profiler import record_function

from spec_ep.rbd import _all2all, _gather_sum, _make_plans, _Plan

__all__ = ["pipelined_plain_combine_dispatch", "pipelined_RBD_combine_dispatch", "make_plans"]


def _chunk_blocks(
    sizes: list[int],
    degree: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Cut every block of a blocked buffer into degree parts, in order.

    A block of n rows gives part c its rows ceil(c * n / degree) up to
    ceil((c + 1) * n / degree), so both ends of an all2all get the same parts from
    the block's size alone.

    Args:
        sizes: Rows in each block of the buffer.
        degree: Parts per block.
        device: Device for the row order.

    Returns:
        order: [sum(sizes)] buffer rows, all blocks' part 0 first, then part 1, ...
        part_sizes: degree lists, the rows each block has in that part.
    """
    count = torch.tensor(sizes, device=device)
    block = torch.arange(len(sizes), device=device).repeat_interleave(count)
    start = count.cumsum(0) - count
    local = torch.arange(sum(sizes), device=device) - start[block]
    part = local * degree // count[block].clamp(min=1)
    edge = lambda n, c: -(-c * n // degree)
    part_sizes = [[edge(n, c + 1) - edge(n, c) for n in sizes] for c in range(degree)]
    return part.sort(stable=True).indices, part_sizes


def pipelined_plain_combine_dispatch(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    expert: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    route: torch.Tensor,
    E: int,
    degree: int,
    ep_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Dispatch, run the experts and combine with plain all2alls, pipelined in chunks.

    Collective over ep_group. Sends one row per (token, expert) pair. With degree 1
    it does what a plain all2all does, with a fused merge.

    Args:
        tokens: [num_tokens, H] tokens on this rank.
        weights: [num_tokens, k] combine weights, where weights[t, j] scales the
            output of expert route[t, j] for token t.
        expert: Maps [num_inputs, H] rows and their [num_inputs] expert ids to
            [num_inputs, H] outputs, in the same order. Called once per chunk.
        route: [num_tokens, k] experts each token is routed to. Experts must be placed
            contiguously, E // world per rank of ep_group.
        E: Total number of experts across all ranks.
        degree: Chunks to pipeline the layer in.
        ep_group: Process group holding the experts. None means the global group.

    Returns:
        output: [num_tokens, H] weighted sum of each token's expert outputs, in input
            order.
    """
    world = dist.get_world_size(ep_group)
    num_tokens, k = route.shape
    H, device = tokens.shape[1], route.device

    with record_function("plain/plan"):
        copy_rank = route.flatten() // (E // world)
        order = copy_rank.argsort(stable=True)
        send = copy_rank.bincount(minlength=world)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ep_group)
        send, recv = send.tolist(), recv.tolist()
        expert_ids = _all2all(route.flatten()[order], send, recv, ep_group)
        send_order, send_parts = _chunk_blocks(send, degree, device)
        recv_order, recv_parts = _chunk_blocks(recv, degree, device)
        send_token = (order // k)[send_order]

    # Issue every chunk's dispatch before any expert runs, so each one only waits
    # for the gather that fills it and for the all2alls ahead of it.
    with record_function("plain/dispatch"):
        dispatched, sent = [], 0
        for c in range(degree):
            rows = tokens[send_token[sent:sent + sum(send_parts[c])]]
            inputs = tokens.new_empty((sum(recv_parts[c]), H))
            work = dist.all_to_all_single(inputs, rows, recv_parts[c], send_parts[c],
                                          group=ep_group, async_op=True)
            dispatched.append((work, inputs, rows))
            sent += rows.shape[0]

    returned = tokens.new_empty((sent, H))
    combined, received, sent = [], 0, 0
    for c, (work, inputs, _) in enumerate(dispatched):
        work.wait()
        with record_function("plain/experts"):
            ids = expert_ids[recv_order[received:received + inputs.shape[0]]]
            outputs = expert(inputs, ids).contiguous()
        with record_function("plain/combine"):
            back = returned[sent:sent + sum(send_parts[c])]
            combined.append((dist.all_to_all_single(back, outputs, send_parts[c], recv_parts[c],
                                                    group=ep_group, async_op=True), outputs))
        received += inputs.shape[0]
        sent += back.shape[0]
    for work, _ in combined:
        work.wait()

    with record_function("plain/merge"):
        # Each copy's row in returned: its place in the send order, then in the chunks.
        position = torch.empty_like(order)
        position[order[send_order]] = torch.arange(order.numel(), device=device)
        return _gather_sum(returned, position.view(num_tokens, k), weights)


def make_plans(
    route: torch.Tensor,
    weights: torch.Tensor,
    E: int,
    gpus_per_node: int,
    degree: int,
    ep_group: dist.ProcessGroup | None = None,
    pilot: str = "rail",
) -> list[_Plan]:
    """Plan each of the degree token slices that pipelined_RBD_combine_dispatch sends.

    Collective over ep_group. Slice c holds tokens num_tokens * c // degree up to
    num_tokens * (c + 1) // degree. The slices share one count exchange, one host
    sync and one pilot metadata all2all.

    Args:
        route: [num_tokens, k] experts each token is routed to.
        weights: [num_tokens, k] combine weights.
        E: Total number of experts across all ranks.
        gpus_per_node: Ranks per node.
        degree: Slices to cut the tokens into.
        ep_group: Process group holding the experts. None means the global group.
        pilot: RBD's pilot rule, as in spec_ep.rbd.RBD_combine_dispatch.

    Returns:
        plans: One spec_ep.rbd plan per slice.
    """
    return _make_plans(route, weights, E, gpus_per_node, ep_group, pilot, degree)


def pipelined_RBD_combine_dispatch(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    expert: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    route: torch.Tensor,
    E: int,
    gpus_per_node: int,
    local_group: dist.ProcessGroup,
    degree: int,
    ep_group: dist.ProcessGroup | None = None,
    pilot: str = "rail",
    plans: list[_Plan] | None = None,
) -> torch.Tensor:
    """Dispatch, run the experts and combine through RBD, pipelined in token slices.

    Collective over ep_group and local_group. Every rank must call it with the same
    degree. Each slice goes through RBD's stages as in
    spec_ep.rbd.RBD_combine_dispatch; only the inter-node stage 1 all2alls don't
    wait, so a slice's stage 2, experts and merges overlap its neighbors' stage 1.

    Args:
        tokens: [num_tokens, H] tokens on this rank.
        weights: [num_tokens, k] combine weights, where weights[t, j] scales the
            output of expert route[t, j] for token t.
        expert: Maps [num_inputs, H] rows and their [num_inputs] expert ids to
            [num_inputs, H] outputs, in the same order. Called once per slice.
        route: [num_tokens, k] experts each token is routed to, placed as
            spec_ep.rbd.RBD_combine_dispatch expects.
        E: Total number of experts across all ranks.
        gpus_per_node: Ranks per node. Ranks must be numbered contiguously by node.
        local_group: Process group of this rank's node.
        degree: Slices to pipeline the layer in.
        ep_group: Process group holding the experts. None means the global group.
        pilot: RBD's pilot rule, as in spec_ep.rbd.RBD_combine_dispatch.
        plans: Plans from make_plans() for this routing and degree, made ahead of
            time. None makes them here.

    Returns:
        output: [num_tokens, H] weighted sum of each token's expert outputs, in input
            order.
    """
    num_tokens, H = tokens.shape
    bounds = [num_tokens * c // degree for c in range(degree + 1)]
    if plans is None:
        with record_function("autoep/rbd_plan"):
            plans = make_plans(route, weights, E, gpus_per_node, degree, ep_group, pilot)

    with record_function("autoep/rbd_stage1_dispatch"):
        stage1 = []
        for plan, a in zip(plans, bounds):
            rows = tokens[a + plan.send1_token]
            received = tokens.new_empty((sum(plan.recv1), H))
            work = dist.all_to_all_single(received, rows, plan.recv1, plan.send1,
                                          group=ep_group, async_op=True)
            stage1.append((work, received, rows))

    returning = []
    for plan, (work, received, _) in zip(plans, stage1):
        work.wait()
        start, end = plan.direct
        num_direct = end - start
        with record_function("autoep/rbd_stage2_dispatch"):
            inputs = tokens.new_empty((num_direct + sum(plan.recv2), H))
            _all2all(received[plan.send2_row], plan.send2, plan.recv2, local_group,
                     out=inputs[num_direct:])
            inputs[:num_direct].copy_(received[start:end])
        with record_function("autoep/rbd_experts"):
            outputs = expert(inputs, plan.expert_ids).contiguous()
        with record_function("autoep/rbd_stage2_combine"):
            replicas = _all2all(outputs[num_direct:], plan.recv2, plan.send2, local_group)
            back = outputs.new_empty((sum(plan.recv1), H))
            back[start:end].copy_(outputs[:num_direct])
            _gather_sum(replicas, plan.merge_index, plan.merge_weight, out=back,
                        out_rows=plan.pilot_row)
        with record_function("autoep/rbd_stage1_combine"):
            returned = outputs.new_empty((sum(plan.send1), H))
            returning.append((dist.all_to_all_single(returned, back, plan.send1, plan.recv1,
                                                     group=ep_group, async_op=True),
                              returned, back))

    output = tokens.new_empty((num_tokens, H))
    for plan, a, b, (work, returned, _) in zip(plans, bounds, bounds[1:], returning):
        work.wait()
        with record_function("autoep/rbd_final_merge"):
            _gather_sum(returned, plan.final_index, plan.final_weight, out=output[a:b])
    return output
