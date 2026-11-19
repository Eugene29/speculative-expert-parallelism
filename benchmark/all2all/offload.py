"""Benchmark experts offloaded to host RAM against expert parallelism, per MoE layer.

Expert parallelism sends each token to the ranks that hold its experts. The
alternative timed here (spec_ep.expert_offload) keeps every expert of the layer in
each rank's pinned host memory and only a resident set on its GPU; tokens stay on
their rank and missing experts are copied in over PCIe. Both run the same SwiGLU
experts (DeepSpeed's GroupedExperts with Qwen3.6-35B-A3B's shapes, the same random
weights on every rank), so outputs are checked against each other.

Modes, each timed from routing to combined output on recorded routing:
    plain fused, rbd rail      Expert parallelism (names from benchmark.all2all.comm).
    offload all                Every expert resident: no copies, the floor.
    offload R, cold            R resident experts; after routing, every missing
                               expert is copied in, then all rows run at once.
    offload R, pipe D          The same copies in D groups, rows of loaded experts
                               first and each group's rows as its copies land.
    offload R, prefetch, pipe D   A prediction that recalls --recall of the missing
                               experts is prefetched --lead-ms before the layer
                               starts (untimed, as if under the previous layer); the
                               rest are fetched as in pipe D.
The resident set of a rank is the R experts with the most of its own rows in the
case being timed (an oracle, like every layout in this directory). Fetched experts
are dropped after every call, so no call benefits from the one before.

--max-tokens (from the shared command line) cuts every rank's tokens, to see small
batches: fewer tokens need fewer experts, and expert parallelism's messages shrink.

Usage:
    srun -N 2 --ntasks-per-node=4 \
        python -u -m benchmark.all2all.offload \
        logs/2026_oct/2026-10-16_14-07-50 0 20 39 --scaling weak [--max-tokens 256] \
        [--resident 0 64 128] [--out results.json]
"""
import time

import torch
import torch.distributed as dist
from deepspeed.moe.ep_experts import GroupedExperts

from benchmark.all2all import comm, harness
from spec_ep.expert_offload import OffloadedExperts


def make_weights(
    H: int,
    hidden: int,
    E: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make every expert's weights, the same on every rank.

    Returns:
        w1: [E, hidden, H] gate projections, pinned on the CPU.
        w2: [E, H, hidden] down projections, pinned on the CPU.
        w3: [E, hidden, H] up projections, pinned on the CPU.
    """
    gen = torch.Generator(device=device).manual_seed(0)
    randn = lambda *shape: (torch.randn(*shape, generator=gen, device=device,
                                        dtype=torch.bfloat16) * shape[-1] ** -0.5).cpu().pin_memory()
    return randn(E, hidden, H), randn(E, H, hidden), randn(E, hidden, H)


def local_experts(
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    rank: int,
    world: int,
    device: torch.device,
) -> harness.Expert:
    """Build expert parallelism's share of the experts for this rank.

    Args:
        weights: From make_weights().
        rank: This rank.
        world: Number of ranks.
        device: This rank's GPU.

    Returns:
        expert: Maps [num_inputs, H] rows and their [num_inputs] expert ids to
            [num_inputs, H] outputs, in the same order.
    """
    w1, w2, w3 = weights
    L = w1.shape[0] // world
    experts = GroupedExperts(w1.shape[2], w1.shape[1], L).to(device=device, dtype=w1.dtype)
    with torch.no_grad():
        for mine, w in zip((experts.w1, experts.w2, experts.w3), weights):
            mine.copy_(w[rank * L:(rank + 1) * L])

    def expert(rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        # Rows arrive by source, but the grouped GEMM needs them by expert.
        local_ids = expert_ids - rank * L
        order = local_ids.argsort(stable=True)
        counts = torch.zeros(L, dtype=torch.int32, device=rows.device)
        counts.scatter_add_(0, local_ids, torch.ones_like(local_ids, dtype=torch.int32))
        sorted_outputs = experts(rows[order], counts)
        outputs = sorted_outputs.new_empty(sorted_outputs.shape)
        outputs[order] = sorted_outputs
        return outputs

    return expert


if __name__ == "__main__":
    parser = harness.parser(__doc__)
    parser.add_argument("--expert-hidden", type=int, default=512, help="Width inside an expert")
    parser.add_argument("--resident", type=int, nargs="+", default=[0, 64, 128],
                        help="Resident experts per rank to try")
    parser.add_argument("--degrees", type=int, nargs="+", default=[2, 4], help="Fetch groups to try")
    parser.add_argument("--recall", type=float, default=0.8,
                        help="Share of the missing experts the prefetched prediction holds")
    parser.add_argument("--lead-ms", type=float, default=8.0,
                        help="Head start of the prefetch on the layer")
    args = parser.parse_args()
    E = args.num_experts

    run = harness.launch(args)
    weights = make_weights(args.hidden, args.expert_hidden, E, run.device)
    swiglu = local_experts(weights, run.rank, run.world, run.device)
    offloaded = OffloadedExperts(*weights, run.device)
    records = []

    for case in harness.cases(args, run):
        tokens, route = case.tokens, case.route
        per_expert = route.flatten().bincount(minlength=E)
        by_demand = per_expert.argsort(descending=True).tolist()
        needed = int((per_expert > 0).sum())
        ep = {name: comm.build(name, tokens, case.weights, route, E, run.gpus_per_node,
                               run.local_group) for name in ("plain fused", "rbd rail")}

        # name -> (resident experts, prefetched experts, lead in ms, fetch groups)
        offload = {"offload all": (E, [], 0.0, 1)}
        for R in args.resident:
            missing = [e for e in by_demand[R:needed]]
            gen = torch.Generator().manual_seed(run.rank)
            keep = torch.rand(len(missing), generator=gen) < args.recall
            predicted = [e for e, kept in zip(missing, keep.tolist()) if kept]
            offload[f"offload {R}, cold"] = (R, [], 0.0, 0)
            for D in args.degrees:
                offload[f"offload {R}, pipe {D}"] = (R, [], 0.0, D)
            offload[f"offload {R}, prefetch, pipe {args.degrees[0]}"] = (
                R, predicted, args.lead_ms, args.degrees[0])

        def prepare(prefetch: list[int], lead_ms: float) -> None:
            offloaded.release()
            offloaded.prefetch(prefetch)
            time.sleep(lead_ms / 1e3)

        names = [*ep, *offload]
        stats = torch.zeros(len(names), 2, device=run.device, dtype=torch.float64)
        with torch.no_grad():
            reference = ep["plain fused"](swiglu).float()
            for i, name in enumerate(names):
                if name in ep:
                    fn, before = (lambda mode=ep[name]: mode(swiglu)), None
                else:
                    R, prefetch, lead_ms, D = offload[name]
                    offloaded.set_resident(by_demand[:R])
                    fn = lambda D=D: offloaded.forward(tokens, case.weights, route, degree=D)
                    before = lambda prefetch=prefetch, lead_ms=lead_ms: prepare(prefetch, lead_ms)
                    before()
                output = fn().float()
                stats[i, 0] = (output - reference).abs().max() / reference.abs().max().clamp_min(1e-12)
                stats[i, 1] = harness.time_ms(fn, args.warmup, args.iterations, before)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        results = {name: {"rel_err": row[0], "ms": row[1]} for name, row in zip(names, stats.tolist())}
        harness.print_modes(harness.title(case, run), results, run)

        mean_needed = torch.tensor(float(needed), device=run.device)
        dist.all_reduce(mean_needed)
        mean_needed = mean_needed.item() / run.world
        if run.rank == 0:
            print(f"  a rank's tokens need {mean_needed:.0f} of the {E} experts on average, so "
                  f"offload R fetches about max(0, {mean_needed:.0f} - R) experts per call; "
                  f"prefetch holds {args.recall:.0%} of them, {args.lead_ms:g} ms ahead", flush=True)
        records.append(harness.record(case, run, results=results, needed_experts=mean_needed))
        harness.save(args.out, records, run)

    harness.finish()
