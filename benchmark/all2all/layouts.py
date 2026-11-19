"""Benchmark expert layouts (placements, swaps, replicas) under every dispatch mode.

Assumes the routing is known before the step (oracle) and that moving or copying
experts is free. The layouts come from a file built offline by
benchmark.all2all.build_layouts. A layout is applied by relabeling the routing,
route -> layout.table[rank][route], with world * layout.slots_per_rank slots in
total, so tokens stay where they are and no mode needs to know about layouts.

Every mode of --modes (names from benchmark.all2all.comm) is timed end to end with
identity experts under every layout. Each combination is first checked against plain
with the contiguous layout, using an expert that scales rows by the expert its slot
holds; the error reported is the worst. bf16 rounding alone gives about 1e-2.

The contiguous layout and those named by --profile are also profiled per phase
(benchmark.all2all.harness.phase_profile); --profile-iterations 0 turns that off.
With --trace-dir, the first rank of each node also writes a Chrome trace of each
profile of one case (--trace-case, by default the first).

Usage:
    srun -N 4 --ntasks-per-node=4 \
        python -u -m benchmark.all2all.layouts \
        logs/2026_oct/2026-10-16_14-07-50 0 20 39 --scaling strong weak \
        --layouts /pscratch/sd/e/eku/hot_experts/4n/layouts.pt --out results.json \
        [--only contiguous partition "dup node-demand 64"] \
        [--modes plain "rbd rail" "rbd 2-lane"]
"""
import os

import torch

from benchmark.all2all import comm, harness, layout_file

DEFAULT_MODES = ["plain", "rbd rail", "rbd rail, planned", "rbd 2-lane", "rbd 2-lane, planned"]


def print_table(
    heading: str,
    modes: list[str],
    ms: dict[tuple[str, str], float],
    stats: dict[str, dict],
) -> None:
    """Print one case: a line per layout with its statistics and each mode's time.

    Args:
        heading: The case's title.
        modes: Timed mode names, the columns.
        ms: (mode, layout) -> milliseconds.
        stats: Layout -> its statistics from the layouts file.
    """
    print(f"\n=== {heading}", flush=True)
    print(f"  {'layout':>20}  moved  +slots  pilots  "
          + "  ".join(f"{m + ' ms':>22} (vs contig)" for m in modes), flush=True)
    for name, st in stats.items():
        cells = "  ".join(f"{ms[m, name]:22.3f} ({ms[m, 'contiguous'] / ms[m, name]:5.2f}x)   "
                          for m in modes)
        print(f"  {name:>20}  {st['experts_moved']:5d}  {st.get('replica_slots_per_rank', 0):6d}  "
              f"{st['pilots']:6d}  {cells}", flush=True)
    for m in modes:
        best = min(stats, key=lambda name: ms[m, name])
        print(f"  fastest for {m}: {best}, {ms[m, best]:.3f} ms", flush=True)


if __name__ == "__main__":
    parser = harness.parser(__doc__)
    parser.add_argument("--layouts", required=True, help="File from benchmark.all2all.build_layouts")
    parser.add_argument("--only", nargs="*", help="Layouts to time. Default: all in the file")
    parser.add_argument("--modes", nargs="+", default=DEFAULT_MODES,
                        help="Mode names from benchmark.all2all.comm")
    parser.add_argument("--profile", nargs="*", default=[],
                        help="Layouts to profile per phase, besides contiguous")
    parser.add_argument("--profile-iterations", type=int, default=5)
    parser.add_argument("--trace-dir", help="Write Chrome traces of each profile here")
    parser.add_argument("--trace-case", help='Case to trace, such as "strong 20"')
    args = parser.parse_args()

    run = harness.launch(args)
    file = layout_file.load(args.layouts, run.world, run.gpus_per_node)
    E, G = file["E"], run.gpus_per_node
    if args.only is not None and "contiguous" not in args.only:
        args.only = ["contiguous", *args.only]
    if args.trace_dir and run.rank == 0:
        os.makedirs(args.trace_dir, exist_ok=True)
    trace_case = args.trace_case or f"{args.scaling[0]} {args.layers[0]}"
    records = []

    for case in harness.cases(args, run):
        layouts = layout_file.case_layouts(file, case.name, run.device, args.only)
        by_owner = lambda owner: (lambda rows, slots: rows * ((owner[slots] + 1) / E)
                                  .to(rows.dtype).unsqueeze(-1))
        with torch.no_grad():
            reference = comm.plain_combine_dispatch(
                case.tokens, case.weights, by_owner(torch.arange(E, device=run.device)),
                case.route, E).float()

        ms, profiles, worst_err = {}, {}, 0.0
        for name, (layout, _) in layouts.items():
            placed = layout.table[run.rank][case.route]
            num_slots = run.world * layout.slots_per_rank
            modes = {m: comm.build(m, case.tokens, case.weights, placed, num_slots, G,
                                   run.local_group) for m in args.modes}
            results = harness.measure(modes, by_owner(layout.owner), args, reference)
            for m, row in results.items():
                ms[m, name] = row["ms"]
                worst_err = max(worst_err, row["rel_err"])
            if not args.profile_iterations or name not in ["contiguous", *args.profile]:
                continue
            for m, mode in modes.items():
                if "planned" in m:
                    continue
                trace = None
                if args.trace_dir and run.rank % G == 0 and case.name == trace_case:
                    tag = f"{case.name} {m} {name}".replace(" ", "_").replace("+", "-")
                    trace = f"{args.trace_dir}/{tag}_rank{run.rank}.json"
                profiles[m, name] = harness.profile_all_ranks(
                    lambda: mode(harness.identity), comm.phases(m), args.profile_iterations, trace)

        if run.rank == 0:
            stats = {name: st for name, (_, st) in layouts.items()}
            print_table(f"{harness.title(case, run)}, oracle | max rel err {worst_err:.1e}",
                        args.modes, ms, stats)
            for (m, name), per_rank in profiles.items():
                harness.print_phases(f"{m} | {name} (end to end {ms[m, name]:.3f} ms)",
                                     comm.phases(m), per_rank)
        records.append(harness.record(
            case, run, max_rel_err=worst_err,
            ms={f"{m} | {name}": v for (m, name), v in ms.items()},
            profiles={f"{m} | {name}": {"phases": comm.phases(m), "per_rank_ms": v.tolist()}
                      for (m, name), v in profiles.items()}))
        harness.save(args.out, records, run)

    harness.finish()
