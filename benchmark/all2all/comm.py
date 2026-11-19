"""Every way to dispatch tokens, run the experts and combine, behind one call shape.

build(name, ...) returns a mode for one rank's tokens: a function expert -> output
that sends each token to its experts' ranks, runs the experts there, and returns the
weighted sum of each token's expert outputs. The benchmarks only pick names.

Names are a base, then options separated by ", ":
    plain            One row per (token, expert) in a single all2all each way
                     (plain_combine_dispatch below), merged with index_add_.
    plain fused      The same, merged with RBD's kernel. Comparing it with plain
                     separates a faster merge from fewer inter-node rows.
    rbd <pilot>      spec_ep.rbd.RBD_combine_dispatch with the pilot rule rail,
                     first, most or even.
    rbd 2-lane       spec_ep.rbd_two_lane: rail pilots, with same-node rows on the
                     node's own group.
Options:
    planned          RBD's plan is made in build(), not in the timed call: what RBD
                     would cost if the plan could be made ahead of time. Not for plain.
    pipe D           spec_ep.expert_pipeline in D chunks. For plain fused and
                     rbd <pilot>.
    slice plans      With pipe D on rbd <pilot>: plan every chunk on its own inside
                     the timed call (D count exchanges, D host syncs), as
                     expert_pipeline did before it planned all chunks in one exchange.
Examples: "rbd rail", "rbd rail, planned", "rbd 2-lane, planned",
"plain fused, pipe 2", "rbd rail, planned, pipe 2", "rbd rail, pipe 2, slice plans".

A placement or layout needs no mode of its own: pass the relabeled routing as route
and the layout's slot count as num_slots.

Usage:
    from benchmark.all2all import comm
    mode = comm.build("rbd rail", tokens, weights, route, E, gpus_per_node, local_group)
    output = mode(expert)
"""
import torch
import torch.distributed as dist
from torch.profiler import record_function

from benchmark.all2all.harness import Expert, Mode
from spec_ep.expert_pipeline import (make_plans, pipelined_plain_combine_dispatch,
                                     pipelined_RBD_combine_dispatch)
from spec_ep.rbd import RBD_combine_dispatch, _combine, _dispatch, _gather_sum, _make_plan
from spec_ep.rbd_two_lane import two_lane_RBD_combine_dispatch

PILOTS = ("rail", "first", "most", "even")

# record_function labels of each kind of mode, in call order, for harness.phase_profile.
PLAIN_PHASES = ["plain/plan", "plain/dispatch", "plain/experts", "plain/combine", "plain/merge"]
RBD_PHASES = ["autoep/rbd_plan", "autoep/rbd_stage1_dispatch", "autoep/rbd_stage2_dispatch",
              "autoep/rbd_experts", "autoep/rbd_stage2_combine", "autoep/rbd_stage1_combine",
              "autoep/rbd_final_merge"]


def plain_combine_dispatch(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    expert: Expert,
    route: torch.Tensor,
    E: int,
    fused_merge: bool = False,
    ep_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Dispatch tokens, run the experts, and combine their outputs with plain all2alls.

    Collective over ep_group. Sends one row per (token, expert) pair, with no
    deduplication across experts on the same node. Takes the same arguments as
    RBD_combine_dispatch, minus the node layout it doesn't need.

    Args:
        tokens: [num_tokens, H] tokens on this rank.
        weights: [num_tokens, k] combine weights, where weights[t, j] scales the
            output of expert route[t, j] for token t.
        expert: Maps [num_inputs, H] rows and their [num_inputs] expert ids to
            [num_inputs, H] outputs, in the same order.
        route: [num_tokens, k] experts each token is routed to. Experts must be placed
            contiguously, E // world per rank of ep_group.
        E: Total number of experts across all ranks.
        fused_merge: If True, merges with RBD's gather-sum kernel. If False, scales
            and adds with index_add_.
        ep_group: Process group holding the experts. None means the global group.

    Returns:
        output: [num_tokens, H] weighted sum of each token's expert outputs, in input
            order.
    """
    world = dist.get_world_size(ep_group)
    experts_per_rank = E // world
    num_tokens, k = route.shape

    # Phases are labeled like RBD's (autoep/rbd_*), for profiles.
    with record_function("plain/plan"):
        # One copy per (token, expert), grouped by the rank holding the expert.
        copy_token = torch.arange(num_tokens, device=route.device).repeat_interleave(k)
        copy_expert = route.flatten()
        copy_rank = copy_expert // experts_per_rank
        order = copy_rank.argsort(stable=True)
        copy_token, copy_expert = copy_token[order], copy_expert[order]
        copy_weight = weights.flatten()[order]

        # Plan: tell each rank how many copies to expect, then which expert each is for.
        send = copy_rank.bincount(minlength=world)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ep_group)
        send, recv = send.tolist(), recv.tolist()
        expert_ids = copy_expert.new_empty(sum(recv))
        dist.all_to_all_single(expert_ids, copy_expert, recv, send, group=ep_group)

    # Dispatch: every copy travels on its own, even if another copy shares its node.
    with record_function("plain/dispatch"):
        inputs = tokens.new_empty((sum(recv), tokens.shape[1]))
        dist.all_to_all_single(inputs, tokens[copy_token], recv, send, group=ep_group)

    with record_function("plain/experts"):
        outputs = expert(inputs, expert_ids)

    # Combine: reverse the dispatch, so rows return in the order of copy_token.
    with record_function("plain/combine"):
        returned = outputs.new_empty((sum(send), outputs.shape[1]))
        dist.all_to_all_single(returned, outputs, send, recv, group=ep_group)

    # Weights are applied on the source rank, so they never cross the network.
    with record_function("plain/merge"):
        if fused_merge:
            position = torch.empty_like(order)
            position[order] = torch.arange(order.numel(), device=order.device)
            return _gather_sum(returned, position.view(num_tokens, k), weights)
        weight = copy_weight.to(returned.dtype).unsqueeze(-1)
        output = returned.new_zeros((num_tokens, returned.shape[1]))
        return output.index_add_(0, copy_token, returned * weight)


def _parse(name: str) -> tuple[str, bool, int | None, bool]:
    """Split a mode name into its base and options, rejecting unknown combinations.

    Returns:
        base: "plain", "plain fused", "rbd <pilot>" or "rbd 2-lane".
        planned: Whether the plan is made in build().
        degree: Chunks to pipeline in, or None.
        slice_plans: Whether every chunk is planned on its own in the timed call.
    """
    base, *options = name.split(", ")
    planned = "planned" in options
    slice_plans = "slice plans" in options
    pipes = [o for o in options if o.startswith("pipe ")]
    known = base in ("plain", "plain fused", "rbd 2-lane") or base in [f"rbd {p}" for p in PILOTS]
    if (not known or len(pipes) > 1 or set(options) - {"planned", "slice plans", *pipes}
            or (planned and base.startswith("plain"))
            or (pipes and base in ("plain", "rbd 2-lane"))
            or (slice_plans and (planned or not pipes or base.startswith("plain")))):
        raise ValueError(f"Unknown mode {name!r}; see benchmark.all2all.comm's docstring.")
    return base, planned, int(pipes[0].split()[1]) if pipes else None, slice_plans


def phases(name: str) -> list[str]:
    """Profiler labels of a mode's phases, in call order.

    Returns:
        phases: PLAIN_PHASES or RBD_PHASES.
    """
    return PLAIN_PHASES if _parse(name)[0].startswith("plain") else RBD_PHASES


def build(
    name: str,
    tokens: torch.Tensor,
    weights: torch.Tensor,
    route: torch.Tensor,
    num_slots: int,
    gpus_per_node: int,
    local_group: dist.ProcessGroup,
) -> Mode:
    """Build the mode called name for this rank's tokens.

    Collective for planned modes, which exchange their plan here; every rank must
    build the same names in the same order.

    Args:
        name: Mode name, as in the module docstring.
        tokens: [num_tokens, H] tokens on this rank.
        weights: [num_tokens, k] combine weights.
        route: [num_tokens, k] slot each copy goes to: expert ids, or a layout's
            slots. Slot p lives on rank p // (num_slots // world).
        num_slots: Slots over all ranks: E, or world * layout.slots_per_rank.
        gpus_per_node: Ranks per node.
        local_group: Process group of this rank's node.

    Returns:
        mode: Function expert -> [num_tokens, H] combined output. Collective.
    """
    base, planned, degree, slice_plans = _parse(name)
    E, G = num_slots, gpus_per_node
    if base.startswith("plain"):
        if degree:
            return lambda expert: pipelined_plain_combine_dispatch(
                tokens, weights, expert, route, E, degree)
        return lambda expert: plain_combine_dispatch(
            tokens, weights, expert, route, E, fused_merge=base == "plain fused")

    two_lane = base == "rbd 2-lane"
    pilot = "rail" if two_lane else base.split()[1]
    if degree and slice_plans:
        bounds = [tokens.shape[0] * c // degree for c in range(degree + 1)]

        def sliced(expert: Expert) -> torch.Tensor:
            with record_function("autoep/rbd_plan"):
                plans = [_make_plan(route[a:b], weights[a:b], E, G, pilot=pilot)
                         for a, b in zip(bounds, bounds[1:])]
            return pipelined_RBD_combine_dispatch(
                tokens, weights, expert, route, E, G, local_group, degree, pilot=pilot, plans=plans)
        return sliced
    if degree:
        plans = make_plans(route, weights, E, G, degree, pilot=pilot) if planned else None
        return lambda expert: pipelined_RBD_combine_dispatch(
            tokens, weights, expert, route, E, G, local_group, degree, pilot=pilot, plans=plans)
    plan = _make_plan(route, weights, E, G, pilot=pilot) if planned else None
    if two_lane:
        return lambda expert: two_lane_RBD_combine_dispatch(
            tokens, weights, expert, route, E, G, local_group, plan=plan)
    if planned:
        def planned_rbd(expert: Expert) -> torch.Tensor:
            inputs = _dispatch(tokens, plan, local_group)
            with record_function("autoep/rbd_experts"):
                outputs = expert(inputs, plan.expert_ids)
            return _combine(outputs, plan, tokens.shape[0], local_group)
        return planned_rbd
    return lambda expert: RBD_combine_dispatch(
        tokens, weights, expert, route, E, G, local_group, pilot=pilot)
