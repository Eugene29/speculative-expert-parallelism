"""Shared harness of the all2all benchmarks: launch, cases, check, time, profile, report.

Every benchmark in this directory is the same experiment with different modes. A
mode is one way to dispatch tokens to their experts, run the experts and combine
their outputs, as a function expert -> output; benchmark.all2all.comm builds them.
The experiment replays recorded routing on every rank, checks each mode's output
against a reference, and times it. This module owns everything except the modes:
    parser(), launch():   the shared command line; NCCL and the node groups.
    cases():              one Case per (scaling, layer): this rank's routing with
                          random tokens and weights.
    gate_weight(), make_gated_tokens(): tokens and a gate weight that make a layer's
                          own top-k gate pick the recorded routing.
    measure():            check every mode against the reference, then time it.
    phase_profile():      CPU, GPU and NCCL time of each labeled phase of a mode.
    overlap_profile():    how much of a mode's GPU work runs while NCCL kernels run.
    print_modes(), record(), save(): the result table and the JSON file.
    finish():             a clean shutdown.

Recorded routing: RUN_DIR/experts_rank{r}.pt holds a [num_layers, num_tokens, k]
tensor of expert ids for recorded rank r, and nothing about the model's shape, so
E and H come from flags, defaulting to Qwen3.6-35B-A3B. Two ways to spread it:
    strong: each recording's tokens are split across world // recordings ranks, so
            the global workload stays the same as ranks are added.
    weak:   rank r replays the whole recording r % recordings, so tokens per rank
            stay the same.
replayed_routing() gives every rank's routing at once, for building layouts offline
that match what a run will replay.

Usage:
    from benchmark.all2all import comm, harness
    args = harness.parser(__doc__).parse_args()
    run = harness.launch(args)
    for case in harness.cases(args, run):
        modes = {name: comm.build(name, case.tokens, case.weights, case.route,
                                  args.num_experts, run.gpus_per_node, run.local_group)
                 for name in ("plain", "rbd rail")}
        results = harness.measure(modes, check_expert, args)
        harness.print_modes(harness.title(case, run), results, run)
    harness.finish()
"""
import argparse
import json
import os
import warnings
from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from benchmark import utils

Expert = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Mode = Callable[[Expert], torch.Tensor]


class Launch(NamedTuple):
    """This rank's place in the run.

    Attributes:
        rank: This rank.
        world: Number of ranks.
        device: This rank's GPU.
        hosts: Hostname of every rank.
        gpus_per_node: Ranks per node.
        local_group: Process group of this rank's node.
    """

    rank: int
    world: int
    device: torch.device
    hosts: list[str]
    gpus_per_node: int
    local_group: dist.ProcessGroup


class Case(NamedTuple):
    """One layer's recorded routing on this rank, with random tokens and weights.

    Attributes:
        name: "<scaling> <layer>", the key of this case in layout files and results.
        scaling: "strong" or "weak".
        layer: Recorded layer.
        route: [num_tokens, k] expert ids of this rank's tokens.
        tokens: [num_tokens, H] bf16 tokens.
        weights: [num_tokens, k] combine weights, each row summing to 1.
    """

    name: str
    scaling: str
    layer: int
    route: torch.Tensor
    tokens: torch.Tensor
    weights: torch.Tensor


def identity(rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
    """Expert that returns its rows, which leaves only communication to time.

    Returns:
        rows: The input rows.
    """
    return rows


def parser(doc: str) -> argparse.ArgumentParser:
    """Command line shared by every benchmark; add a benchmark's own flags to it.

    Args:
        doc: The benchmark's module docstring; its first line is the description.

    Returns:
        parser: With run_dir, layers, --scaling, --num-experts, --hidden,
            --gpus-per-node, --max-tokens, --warmup, --iterations and --out.
    """
    parser = argparse.ArgumentParser(description=doc.split("\n")[0])
    parser.add_argument("run_dir", help="Directory holding experts_rank{r}.pt")
    parser.add_argument("layers", type=int, nargs="+", help="Layers whose routing to replay")
    parser.add_argument("--scaling", nargs="+", choices=["strong", "weak"], default=["strong"],
                        help="weak gives every rank a whole recording instead of a share")
    parser.add_argument("--num-experts", type=int, default=256, help="E, total experts")
    parser.add_argument("--hidden", type=int, default=2048, help="H, token width")
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, help="Keep only this many of each rank's tokens")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed calls before timing")
    parser.add_argument("--iterations", type=int, default=20, help="Timed calls to average")
    parser.add_argument("--out", help="Write every result here as JSON")
    return parser


def launch(args: argparse.Namespace) -> Launch:
    """Start NCCL from the SLURM environment and make the node groups.

    Collective. Ranks must fill at least 2 nodes in blocks of args.gpus_per_node.

    Args:
        args: From parser().

    Returns:
        run: This rank's place in the run.
    """
    rank, world, device = utils.init_dist()
    hosts = utils.check_placement(args.gpus_per_node)
    if args.num_experts % world != 0:
        raise RuntimeError(f"{args.num_experts} experts don't split evenly across {world} ranks.")
    local_group, _ = dist.new_subgroups(group_size=args.gpus_per_node)
    return Launch(rank, world, device, hosts, args.gpus_per_node, local_group)


def load_routing(
    run_dir: str,
    layer: int,
    rank: int,
    world: int,
    E: int,
    scaling: str = "strong",
) -> torch.Tensor:
    """Load one rank's share of one layer's recorded routing.

    Args:
        run_dir: Directory holding experts_rank{r}.pt for each recorded rank.
        layer: Layer whose routing to load.
        rank: Rank to load for.
        world: Number of ranks. For strong scaling, a multiple of the recordings.
        E: Total number of experts. Every recorded id must be below it.
        scaling: "strong" or "weak", as in the module docstring.

    Returns:
        route: [num_tokens, k] expert ids of the rank's tokens, as int64 on the CPU.
    """
    recorded = sum(f.startswith("experts_rank") and f.endswith(".pt") for f in os.listdir(run_dir))
    if recorded == 0 or (scaling == "strong" and world % recorded != 0):
        raise RuntimeError(f"{world} ranks is not a multiple of {recorded} recordings "
                           f"in {run_dir}.")
    if scaling == "weak":
        recording, shards, shard = rank % recorded, 1, 0
    else:
        shards = world // recorded
        recording, shard = rank // shards, rank % shards
    route = torch.load(f"{run_dir}/experts_rank{recording}.pt", map_location="cpu")
    route = route[layer].tensor_split(shards)[shard].long()
    if route.numel() > 0 and (route.min() < 0 or route.max() >= E):
        raise RuntimeError(f"Recorded expert ids span {route.min()}..{route.max()}, "
                           f"outside 0..{E - 1}.")
    return route


def replayed_routing(
    run_dir: str,
    layer: int,
    world: int,
    E: int,
    scaling: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Routing of every rank of a world-rank run, as cases() gives it rank by rank.

    Needs no process group, so layouts can be built offline on one GPU.

    Args:
        run_dir: Directory holding experts_rank{r}.pt.
        layer: Recorded layer.
        world: Ranks in the run.
        E: Total number of experts.
        scaling: "strong" or "weak".
        device: Device for the result.

    Returns:
        route: [num_tokens, k] experts of every token, rank by rank.
        source_rank: [num_tokens] rank each token starts on.
    """
    routes = [load_routing(run_dir, layer, r, world, E, scaling) for r in range(world)]
    source = torch.cat([torch.full((x.shape[0],), r) for r, x in enumerate(routes)])
    return torch.cat(routes).to(device), source.to(device)


def make_inputs(
    route: torch.Tensor,
    H: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make random tokens and weights for the given routing.

    Args:
        route: [num_tokens, k] expert ids of this rank's tokens.
        H: Hidden size of each token.
        device: Device to put the tensors on.
        seed: Seed for the random values, so each rank's inputs are reproducible.

    Returns:
        tokens: [num_tokens, H] bf16 tokens.
        weights: [num_tokens, k] weights, each row summing to 1.
    """
    num_tokens, k = route.shape
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens = torch.randn(num_tokens, H, generator=gen, device=device, dtype=torch.bfloat16)
    # Softmax over each token's k experts, like a router renormalizing its top-k gates.
    # Kept in float32 so rounding doesn't make the modes' outputs differ.
    weights = torch.randn(num_tokens, k, generator=gen, device=device).softmax(dim=-1)
    return tokens, weights


def gate_weight(E: int, H: int, device: torch.device) -> torch.Tensor:
    """Gate weight that reads each token's logits from its first E dims.

    With make_gated_tokens(), it lets a layer that routes with its own gate replay
    recorded routing: the routing goes in through the gate, not around it.

    Returns:
        wg: [E, H] float32, [I_E | 0].
    """
    wg = torch.zeros(E, H, device=device)
    wg[:, :E] = torch.eye(E, device=device)
    return wg


def make_gated_tokens(
    route: torch.Tensor,
    H: int,
    E: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Make random tokens whose first E dims hold gate logits that give route.

    Each token's logits are its combine weights (a softmax over its k experts, largest
    first) at its recorded experts and -1 at every other expert, so a top-k of the
    logits returns the recorded experts in recorded order.

    Args:
        route: [num_tokens, k] expert ids of this rank's tokens.
        H: Token width. At least E.
        E: Total number of experts.
        device: Device to put the tokens on.
        seed: Seed for the random values.

    Returns:
        tokens: [num_tokens, H] bf16 tokens.
    """
    num_tokens, k = route.shape
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens = torch.randn(num_tokens, H, generator=gen, device=device, dtype=torch.bfloat16)
    weights = torch.randn(num_tokens, k, generator=gen, device=device).softmax(dim=-1)
    weights = weights.sort(dim=-1, descending=True).values
    logits = torch.full((num_tokens, E), -1.0, device=device)
    tokens[:, :E] = logits.scatter_(1, route, weights).to(tokens.dtype)
    return tokens


def cases(args: argparse.Namespace, run: Launch) -> Iterator[Case]:
    """Yield this rank's case for every scaling and layer on the command line.

    Args:
        args: From parser().
        run: From launch().

    Returns:
        cases: One Case per (scaling, layer), scalings outermost.
    """
    for scaling in args.scaling:
        for layer in args.layers:
            route = load_routing(args.run_dir, layer, run.rank, run.world, args.num_experts,
                                 scaling)[:args.max_tokens].to(run.device)
            tokens, weights = make_inputs(route, args.hidden, run.device, seed=run.rank)
            yield Case(f"{scaling} {layer}", scaling, layer, route, tokens, weights)


def time_ms(
    fn: Callable[[], torch.Tensor],
    warmup: int,
    iterations: int,
    before: Callable[[], None] | None = None,
) -> float:
    """Time fn on every rank and report the slowest rank's average.

    Collective. Runs warmup untimed calls, then iterations timed ones.

    Args:
        fn: Function to time, the same on every rank.
        warmup: Untimed calls before timing.
        iterations: Timed calls to average over.
        before: Untimed setup to run ahead of every call, warmups included.

    Returns:
        ms: Average milliseconds per call on the slowest rank.
    """
    before = before or (lambda: None)
    # Warmup also builds the NCCL communicators each group creates on first use.
    for _ in range(warmup):
        before()
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for start, end in zip(starts, ends):
        # Line all ranks up so each call is timed on its own.
        dist.barrier()
        before()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()

    # A rank's call isn't done until its slowest peer finishes, so take the max rank.
    avg = sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / iterations
    ms = torch.tensor(avg, device=torch.cuda.current_device())
    dist.all_reduce(ms, op=dist.ReduceOp.MAX)
    return ms.item()


def count_syncs(fn: Callable[[], torch.Tensor]) -> int:
    """Count host syncs in one call of fn.

    Args:
        fn: Function to run.

    Returns:
        syncs: Sync warnings raised during the call.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        fn()
        torch.cuda.set_sync_debug_mode("default")
    return sum("synchroniz" in str(w.message) for w in caught)


def measure(
    modes: dict[str, Mode],
    check_expert: Expert,
    args: argparse.Namespace,
    reference: torch.Tensor | None = None,
    experts: dict[str, Expert] | None = None,
    syncs: bool = False,
) -> dict[str, dict[str, float]]:
    """Check every mode against a reference, then time it.

    Collective. Each mode runs once with check_expert and its output is compared
    with the reference; then it is timed with each expert of experts.

    Args:
        modes: Name -> mode, the same on every rank and in the same order.
        check_expert: Expert for the check. It should treat rows differently per
            expert (or rank), so a misrouted row changes the output.
        args: From parser(), for warmup and iterations.
        reference: [num_tokens, H] float32 expected output of the check. None runs
            the first mode with check_expert to get it.
        experts: Result column -> expert to time with. None times identity experts
            under the column "ms".
        syncs: Also count host syncs per call, under "syncs".

    Returns:
        results: Mode -> {"rel_err": worst relative error over ranks, one column per
            timed expert: slowest rank's mean ms, and "syncs" if asked}. The same on
            every rank.
    """
    experts = {"ms": identity} if experts is None else experts
    columns = ["rel_err", *experts] + ["syncs"] * syncs
    with torch.no_grad():
        if reference is None:
            reference = next(iter(modes.values()))(check_expert).float()
        stats = torch.zeros(len(modes), len(columns), device=reference.device, dtype=torch.float64)
        for i, mode in enumerate(modes.values()):
            output = mode(check_expert).float()
            stats[i, 0] = (output - reference).abs().max() / reference.abs().max().clamp_min(1e-12)
            for j, expert in enumerate(experts.values()):
                stats[i, 1 + j] = time_ms(lambda: mode(expert), args.warmup, args.iterations)
            if syncs:
                stats[i, -1] = count_syncs(lambda: mode(next(iter(experts.values()))))
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    return {name: dict(zip(columns, row)) for name, row in zip(modes, stats.tolist())}


def _run_profiled(
    fn: Callable[[], torch.Tensor],
    iterations: int,
    trace_path: str | None,
) -> list:
    """Run fn under torch.profiler, a barrier before each call as in time_ms.

    Collective.

    Returns:
        events: The profiler's kineto events of every call.
    """
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iterations):
            dist.barrier()
            fn()
        torch.cuda.synchronize()
    if trace_path is not None:
        prof.export_chrome_trace(trace_path)
    return prof.profiler.kineto_results.events()


def _gpu_activities(
    events: list,
    phases: list[str],
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, bool, tuple[int, int, int] | None]]]:
    """Find every labeled phase's CPU ranges and the phase each GPU activity belongs to.

    A GPU activity (kernel, memcpy or memset, on any stream, NCCL's included) belongs
    to the phase whose CPU range holds the CPU op that launched it (its linked
    correlation id), or, for launches with no CPU op (Triton's), whose compute-stream
    span it ran in.

    Returns:
        ranges: (start ns, end ns, phase index) of every CPU range of a phase.
        activities: (start ns, end ns, is an NCCL kernel, owning range or None) of
            every GPU activity.
    """
    index = {name: i for i, name in enumerate(phases)}
    ranges = []
    launch = {}  # correlation id of each CPU event -> its start, where GPU work links
    gpu_ranges = []  # (start, end, CPU range) of each phase's span on the compute stream
    for e in events:
        if e.device_type() != DeviceType.CPU:
            continue
        launch[e.correlation_id()] = e.start_ns()
        if e.name() in index:
            ranges.append((e.start_ns(), e.end_ns(), index[e.name()]))
    for e in events:
        if e.device_type() == DeviceType.CUDA and e.is_user_annotation() and e.name() in index:
            t = launch.get(e.correlation_id())
            owner = next((r for r in ranges if r[0] <= t <= r[1]), None) if t is not None else None
            if owner is not None:
                gpu_ranges.append((e.start_ns(), e.end_ns(), owner))
    activities = []
    for e in events:
        if e.device_type() != DeviceType.CUDA or e.is_user_annotation():
            continue
        t = launch.get(e.linked_correlation_id())
        owner = next((r for r in ranges if r[0] <= t <= r[1]), None) if t is not None else None
        if owner is None:
            owner = next((r for a, b, r in gpu_ranges if a <= e.start_ns() < b), None)
        activities.append((e.start_ns(), e.end_ns(), e.name().startswith("ncclDevKernel"), owner))
    return ranges, activities


def phase_profile(
    fn: Callable[[], torch.Tensor],
    phases: list[str],
    iterations: int,
    trace_path: str | None = None,
) -> torch.Tensor:
    """Profile fn and measure each labeled phase on this rank.

    Collective. GPU activities are assigned to phases as in _gpu_activities().

    Args:
        fn: Function to profile, the same on every rank.
        phases: record_function labels to measure.
        iterations: Profiled calls to average over.
        trace_path: If given, where to write this rank's Chrome trace.

    Returns:
        ms: [len(phases), 4] per call: CPU span; GPU span, from the phase's first GPU
            activity start to its last one's end; time in NCCL kernels; time in its
            other GPU activities.
    """
    ranges, activities = _gpu_activities(_run_profiled(fn, iterations, trace_path), phases)
    ms = torch.zeros(len(phases), 4, dtype=torch.float64)
    first, last = {}, {}  # per CPU range: GPU start and end
    for start, end, is_nccl, owner in activities:
        if owner is None:
            continue
        ms[owner[2], 2 if is_nccl else 3] += end - start
        first[owner] = min(first.get(owner, start), start)
        last[owner] = max(last.get(owner, end), end)
    for r in ranges:
        ms[r[2], 0] += r[1] - r[0]
        if r in first:
            ms[r[2], 1] += last[r] - first[r]
    return ms / iterations / 1e6


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping intervals.

    Returns:
        merged: Disjoint intervals in order.
    """
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _shared(x: list[tuple[int, int]], y: list[tuple[int, int]]) -> int:
    """Total length covered by both of two lists of disjoint, sorted intervals.

    Returns:
        length: Time in both.
    """
    i = j = total = 0
    while i < len(x) and j < len(y):
        total += max(0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return total


OVERLAP_COLUMNS = ["gpu busy", "nccl", "other", "nccl & other", "experts", "experts & nccl"]


def overlap_profile(
    fn: Callable[[], torch.Tensor],
    phases: list[str],
    experts_phase: str,
    iterations: int,
    trace_path: str | None = None,
) -> torch.Tensor:
    """Profile fn and measure how much of its GPU work runs while NCCL kernels run.

    Collective. Times are wall time the GPU spent with at least one such activity
    running (unions of intervals), not sums over kernels.

    Args:
        fn: Function to profile, the same on every rank.
        phases: record_function labels of fn's phases.
        experts_phase: The label, one of phases, of the expert compute.
        iterations: Profiled calls to average over.
        trace_path: If given, where to write this rank's Chrome trace.

    Returns:
        ms: [6] per call, as OVERLAP_COLUMNS: the GPU ran anything; ran an NCCL
            kernel; ran anything else; ran both at once; ran expert compute; ran
            expert compute and an NCCL kernel at once.
    """
    _, activities = _gpu_activities(_run_profiled(fn, iterations, trace_path), phases)
    experts_index = phases.index(experts_phase)
    nccl = _union([(a, b) for a, b, is_nccl, _ in activities if is_nccl])
    other = _union([(a, b) for a, b, is_nccl, _ in activities if not is_nccl])
    experts = _union([(a, b) for a, b, is_nccl, owner in activities
                      if not is_nccl and owner is not None and owner[2] == experts_index])
    length = lambda spans: sum(b - a for a, b in spans)
    ns = [length(_union(nccl + other)), length(nccl), length(other), _shared(nccl, other),
          length(experts), _shared(experts, nccl)]
    return torch.tensor(ns, dtype=torch.float64) / iterations / 1e6


def profile_all_ranks(
    fn: Callable[[], torch.Tensor],
    phases: list[str],
    iterations: int,
    trace_path: str | None = None,
) -> torch.Tensor:
    """Run phase_profile on every rank and gather the results.

    Collective.

    Args:
        fn: Function to profile, the same on every rank.
        phases: record_function labels to measure.
        iterations: Profiled calls to average over.
        trace_path: If given, where this rank writes its Chrome trace.

    Returns:
        ms: [world, len(phases), 4] phase_profile's result of every rank, on the CPU.
    """
    return gather_ranks(phase_profile(fn, phases, iterations, trace_path))


def gather_ranks(local: torch.Tensor) -> torch.Tensor:
    """Gather one same-shaped CPU tensor from every rank.

    Collective.

    Returns:
        everyone: [world, *local.shape] every rank's tensor, on the CPU.
    """
    local = local.to(torch.device("cuda", torch.cuda.current_device())).contiguous()
    everyone = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(everyone, local)
    return torch.stack(everyone).cpu()


def print_phases(label: str, phases: list[str], per_rank_ms: torch.Tensor) -> None:
    """Print one profile from profile_all_ranks as mean / max over ranks.

    Args:
        label: What was profiled.
        phases: The profiled labels.
        per_rank_ms: [world, len(phases), 4] from profile_all_ranks().
    """
    print(f"  phases of {label}: CPU span, GPU span, NCCL kernels, other GPU work, as mean/max "
          "over ranks (slowest rank)", flush=True)
    for p, phase in enumerate(phases):
        cells = []
        for c in range(4):
            col = per_rank_ms[:, p, c]
            cells.append(f"{col.mean():.3f}/{col.max():.3f} (r{col.argmax().item()})")
        print(f"      {phase.split('/')[-1]:>20}: cpu {cells[0]}, gpu {cells[1]}, "
              f"nccl {cells[2]}, other {cells[3]}", flush=True)


def title(case: Case, run: Launch) -> str:
    """Heading of one case's results.

    Returns:
        text: Layer, tokens per rank, scaling, and the nodes of the run.
    """
    G = run.gpus_per_node
    return (f"layer {case.layer}, {case.route.shape[0]} tokens/rank, {case.scaling} scaling | "
            f"{run.world // G} nodes x {G} GPUs: {', '.join(run.hosts[::G])}")


def print_modes(heading: str, results: dict[str, dict[str, float]], run: Launch) -> None:
    """Print one case's measure() results on rank 0, one line per mode.

    Speedups are of the first timed column, against the first mode.

    Args:
        heading: From title().
        results: From measure().
        run: From launch().
    """
    if run.rank != 0:
        return
    print(f"\n=== {heading}", flush=True)
    timed = [c for c in next(iter(results.values())) if c not in ("rel_err", "syncs")]
    base = next(iter(results.values()))[timed[0]]
    width = max(len(name) for name in results)
    for name, row in results.items():
        cells = [f"{row[c]:8.3f} {c}" for c in timed]
        cells.insert(1, f"{base / row[timed[0]]:5.2f}x vs {next(iter(results))}")
        if "syncs" in row:
            cells.append(f"{int(row['syncs'])} host syncs")
        print(f"  {name:>{width}}: " + " | ".join(cells) + f" | rel err {row['rel_err']:.1e}",
              flush=True)


def save(path: str | None, records: list[dict], run: Launch) -> None:
    """Write the results collected so far as JSON, on rank 0.

    Call it after every case, so a run that dies keeps what it finished.

    Args:
        path: Output file, or None to write nothing.
        records: One JSON-ready dict per finished case.
        run: From launch().
    """
    if path and run.rank == 0:
        with open(path, "w") as f:
            json.dump(records, f)


def finish() -> None:
    """Line the ranks up and shut NCCL down, so no rank exits under its peers.

    Collective.
    """
    dist.barrier()
    dist.destroy_process_group()


def record(case: Case, run: Launch, **fields: object) -> dict:
    """Start a JSON record of one case with what every benchmark reports.

    Args:
        case: The case.
        run: From launch().
        **fields: The benchmark's own results.

    Returns:
        record: Scaling, layer, tokens per rank, nodes and hosts, plus fields.
    """
    G = run.gpus_per_node
    return {"scaling": case.scaling, "layer": case.layer, "tokens_per_rank": case.route.shape[0],
            "nodes": run.world // G, "hosts": run.hosts[::G], **fields}
