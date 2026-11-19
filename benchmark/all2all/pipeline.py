"""Benchmark pipelining expert communication with expert compute, for plain all2all and RBD.

Times spec_ep.expert_pipeline against the unpipelined paths on recorded routing, with
real expert compute: DeepSpeed's GroupedExperts (the grouped-GEMM SwiGLU experts
AutoEP runs) with Qwen3.6-35B-A3B's shapes and random weights, called the way
AutoEP's RBD route calls them (rows sorted by expert, then unsorted).

Modes (names from benchmark.all2all.comm), each timed from routing to combined
output. By default, for every D of --degrees:
    plain fused, rbd rail, rbd 2-lane:            unpipelined.
    plain fused, pipe D and rbd rail, pipe D:     pipelined, RBD planning all chunks
                                                  in one exchange inside the timed call.
    rbd rail, pipe D, slice plans:                pipelined, RBD planning each chunk
                                                  on its own inside the timed call.
    rbd rail, planned and rbd 2-lane, planned:    plan made before the timed call.
    rbd rail, planned, pipe D:                    pipelined with every chunk's plan
                                                  made before.
Every mode is timed twice: with the real experts, and with identity experts, which
leaves only communication. The difference of the two for an unpipelined mode is its
expert compute, the most that pipelining could hide.

Each mode is first checked against the first mode with the real experts; bf16
rounding alone gives about 1e-2.

--overlap also profiles every mode with the real experts and reports how much of the
expert compute ran while an NCCL kernel was running, which is what pipelining is
for. With --trace-dir, the first rank of every node leaves its Chrome trace of those
profiled calls there, as <scaling>_<layer>_<mode>_rank<r>.json.

Usage:
    srun -N 4 --ntasks-per-node=4 \
        python -u -m benchmark.all2all.pipeline \
        logs/2026_oct/2026-10-16_14-07-50 0 20 39 --scaling strong weak [--out results.json] \
        [--overlap --trace-dir traces]
"""
import os

import torch
from deepspeed.moe.ep_experts import GroupedExperts

from benchmark.all2all import comm, harness


def make_experts(
    H: int,
    hidden: int,
    experts_per_rank: int,
    first_expert: int,
    device: torch.device,
    seed: int,
) -> harness.Expert:
    """Build this rank's experts with random weights.

    Args:
        H: Token width.
        hidden: Width inside each expert's SwiGLU MLP.
        experts_per_rank: Experts on this rank.
        first_expert: Id of this rank's first expert.
        device: This rank's GPU.
        seed: Seed for the weights.

    Returns:
        expert: Maps [num_inputs, H] rows and their [num_inputs] expert ids to
            [num_inputs, H] outputs, in the same order.
    """
    experts = GroupedExperts(H, hidden, experts_per_rank).to(device=device, dtype=torch.bfloat16)
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for w in experts.parameters():
            w.copy_(torch.randn(w.shape, generator=gen, device=device) * w.shape[-1] ** -0.5)

    def expert(rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        # Rows arrive by source, but the grouped GEMM needs them by expert.
        local_ids = expert_ids - first_expert
        order = local_ids.argsort(stable=True)
        # scatter_add_ rather than bincount, which syncs with the host to size its output.
        counts = torch.zeros(experts_per_rank, dtype=torch.int32, device=rows.device)
        counts.scatter_add_(0, local_ids, torch.ones_like(local_ids, dtype=torch.int32))
        sorted_outputs = experts(rows[order], counts)
        outputs = sorted_outputs.new_empty(sorted_outputs.shape)
        outputs[order] = sorted_outputs
        return outputs

    return expert


def measure_overlap(
    modes: dict[str, harness.Mode],
    expert: harness.Expert,
    case: harness.Case,
    run: harness.Launch,
    trace_dir: str | None,
    iterations: int = 5,
) -> dict[str, dict[str, float]]:
    """Profile every mode and report its GPU overlap, as the mean over ranks.

    Collective. Prints one line per mode on rank 0.

    Args:
        modes: Name -> mode, the same on every rank and in the same order.
        expert: The real experts.
        case: The case the modes were built for, for the trace names.
        run: From launch().
        trace_dir: Where the first rank of every node writes its traces, or None.
        iterations: Profiled calls per mode.

    Returns:
        overlap: Mode -> {column of harness.OVERLAP_COLUMNS: mean ms per call}.
    """
    overlap = {}
    for name, mode in modes.items():
        trace = None
        if trace_dir and run.rank % run.gpus_per_node == 0:
            label = f"{case.name}_{name}".replace(", ", "_").replace(" ", "_")
            trace = os.path.join(trace_dir, f"{label}_rank{run.rank}.json")
        phases = comm.phases(name)
        experts_phase = next(p for p in phases if p.endswith("experts"))
        local = harness.overlap_profile(lambda: mode(expert), phases, experts_phase, iterations,
                                        trace)
        overlap[name] = dict(zip(harness.OVERLAP_COLUMNS,
                                 harness.gather_ranks(local).mean(dim=0).tolist()))
    if run.rank == 0:
        print("  GPU overlap, mean ms per call over ranks: expert compute, of which under an "
              "NCCL kernel | all NCCL | all other GPU work, of which under NCCL", flush=True)
        width = max(len(name) for name in overlap)
        for name, row in overlap.items():
            hidden = row["experts & nccl"] / max(row["experts"], 1e-9)
            print(f"  {name:>{width}}: experts {row['experts']:6.3f}, {row['experts & nccl']:6.3f} "
                  f"under NCCL ({hidden:4.0%}) | nccl {row['nccl']:7.3f} | other "
                  f"{row['other']:6.3f}, {row['nccl & other']:6.3f} under NCCL", flush=True)
    return overlap


if __name__ == "__main__":
    parser = harness.parser(__doc__)
    parser.add_argument("--expert-hidden", type=int, default=512, help="Width inside an expert")
    parser.add_argument("--degrees", type=int, nargs="+", default=[2], help="Chunks to try")
    parser.add_argument("--modes", nargs="+", help="Mode names from benchmark.all2all.comm, "
                        "instead of the default set")
    parser.add_argument("--overlap", action="store_true",
                        help="Also profile how much expert compute runs under NCCL kernels")
    parser.add_argument("--trace-dir", help="With --overlap, leave Chrome traces here")
    args = parser.parse_args()
    names = args.modes or (
        ["plain fused", "rbd rail", "rbd rail, planned", "rbd 2-lane", "rbd 2-lane, planned"]
        + [mode for d in args.degrees
           for mode in (f"plain fused, pipe {d}", f"rbd rail, pipe {d}, slice plans",
                        f"rbd rail, pipe {d}", f"rbd rail, planned, pipe {d}")])

    run = harness.launch(args)
    if args.trace_dir and run.rank == 0:
        os.makedirs(args.trace_dir, exist_ok=True)
    E, L = args.num_experts, args.num_experts // run.world
    swiglu = make_experts(args.hidden, args.expert_hidden, L, run.rank * L, run.device, run.rank)
    records = []

    for case in harness.cases(args, run):
        modes = {name: comm.build(name, case.tokens, case.weights, case.route, E,
                                  run.gpus_per_node, run.local_group) for name in names}
        results = harness.measure(modes, swiglu, args,
                                  experts={"ms with experts": swiglu, "ms identity": harness.identity})
        harness.print_modes(harness.title(case, run), results, run)
        overlap = None
        if args.overlap:
            overlap = measure_overlap(modes, swiglu, case, run, args.trace_dir)
        records.append(harness.record(case, run, results=results, overlap=overlap))
        harness.save(args.out, records, run)

    harness.finish()
