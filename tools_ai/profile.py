"""Answer questions about torch-profiler traces without opening them.

Reads the traces of the layer benchmark and of the model (see tools_ai/trace.py) and
prints short tables:
    overview: where the forward's time went, per step, and its longest idle gaps.
    window: every event between two times. Take the times from overview.
    kernels: the kernels that cost the most, with the step and operation behind them.
    compare: two traces side by side, step by step and kernel by kernel.
    ranks: one mode's traces of every rank, to find the slow rank.

GPU time is split into compute, comm (NCCL and DeepEP kernels) and copy (memcpy,
memset). Comm is hidden while a compute or copy event runs on another stream, and
exposed otherwise. A step's `limit` says what holds it back:
    comm: comm kernels run for at least half of the step's wall time.
    CPU: the GPU is idle for at least half of it, so the GPU waits for the CPU.
    GPU: launches wait 0.1 ms or more on average, so the CPU waits for the GPU.

Usage:
    tools_ai/bin/profile overview logs/RUN/traces/plain_rank0.json
    tools_ai/bin/profile window logs/RUN/traces/plain_rank0.json --start 120 --end 125
    tools_ai/bin/profile kernels logs/RUN/traces/plain_rank0.json --step plain/plan
    tools_ai/bin/profile compare logs/RUN/traces/plain_rank0.json logs/RUN/traces/rbd_rank0.json
    tools_ai/bin/profile ranks logs/RUN/traces rbd
"""
import argparse
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from tools_ai.trace import SEP, Cover, GpuEvent, Trace, load_trace

COMM_SHARE, IDLE_SHARE, QUEUE_MS = 0.5, 0.5, 0.1
TINY_MS = 0.01
OUTSIDE = "(outside any step)"


class Summary(NamedTuple):
    """Where one forward's time went. Times in ms, inside the forward only."""

    wall_ms: float
    busy_ms: float     # some GPU event runs
    compute_ms: float
    comm_ms: float
    hidden_ms: float   # comm while a compute or copy event runs
    copy_ms: float
    events: int
    streams: int
    queue_ms: float    # mean wait of a launch


class StepRow(NamedTuple):
    """One step path, summed over its calls. GPU columns include the steps inside it."""

    path: str
    calls: int
    wall_ms: float     # CPU-side time of its spans
    gpu_ms: float      # time its own GPU events run
    comm_ms: float
    compute_ms: float
    idle_ms: float     # part of wall_ms with no GPU event of any step running
    queue_ms: float    # mean wait of its launches
    limit: str         # comm, CPU, GPU or -


class Gap(NamedTuple):
    """A stretch of the forward with no GPU event running."""

    start_ms: float
    end_ms: float
    step: str          # innermost step at its middle
    cpu: str           # the CPU operation or CUDA call that fills at least half of it


def cover(events: Iterable[GpuEvent], wall_ms: float, kinds: tuple[str, ...] = ()) -> Cover:
    """Cover the time the events run inside the forward, optionally of some kinds only."""
    return Cover(
        (max(e.start_ms, 0.0), min(e.start_ms + e.dur_ms, wall_ms)) for e in events
        if (not kinds or e.kind in kinds) and e.start_ms < wall_ms and e.start_ms + e.dur_ms > 0
    )


def inside(trace: Trace) -> list[GpuEvent]:
    """Return the GPU events that run during the forward, leaving out setup before it."""
    return [e for e in trace.gpu if e.start_ms < trace.wall_ms and e.start_ms + e.dur_ms > 0]


def mean(values: list[float]) -> float:
    """Return the mean, 0 for no values."""
    return sum(values) / len(values) if values else 0.0


def summarize(trace: Trace) -> Summary:
    """Split the forward into busy and idle, and its GPU time by kind.

    Returns:
        summary: the totals of the trace.
    """
    wall, events = trace.wall_ms, inside(trace)
    comm, work = cover(trace.gpu, wall, ("comm",)), cover(trace.gpu, wall, ("compute", "copy"))
    return Summary(
        wall_ms=wall,
        busy_ms=cover(trace.gpu, wall).total(),
        compute_ms=cover(trace.gpu, wall, ("compute",)).total(),
        comm_ms=comm.total(),
        hidden_ms=comm.overlap(work),
        copy_ms=cover(trace.gpu, wall, ("copy",)).total(),
        events=len(events),
        streams=len({e.stream for e in events}),
        queue_ms=mean([e.queue_ms for e in events]),
    )


def step_rows(trace: Trace) -> list[StepRow]:
    """Sum every step path over its calls and say what limits it.

    Returns:
        rows: one per path in order of first call, then the GPU events outside every step.
    """
    wall = trace.wall_ms
    busy = cover(trace.gpu, wall)
    spans = defaultdict(list)
    for step in trace.steps:
        spans[step.name].append(step)
    events = defaultdict(list)
    for e in inside(trace):
        events[e.step].append(e)

    rows = []
    for path, calls in spans.items():
        own = [e for p, es in events.items() if p == path or p.startswith(path + SEP) for e in es]
        step_wall = sum(s.dur_ms for s in calls)
        idle = max(step_wall - sum(busy.within(s.start_ms, s.start_ms + s.dur_ms) for s in calls), 0.0)
        comm, queue = cover(own, wall, ("comm",)).total(), mean([e.queue_ms for e in own])
        if step_wall and comm >= COMM_SHARE * step_wall:
            limit = "comm"
        elif step_wall and idle >= IDLE_SHARE * step_wall:
            limit = "CPU"
        else:
            limit = "GPU" if queue >= QUEUE_MS else "-"
        rows.append(StepRow(path, len(calls), step_wall, cover(own, wall).total(), comm,
                            cover(own, wall, ("compute",)).total(), idle, queue, limit))
    outside = events.get("", [])
    if outside:
        rows.append(StepRow(OUTSIDE, 0, 0.0, cover(outside, wall).total(),
                            cover(outside, wall, ("comm",)).total(),
                            cover(outside, wall, ("compute",)).total(), 0.0,
                            mean([e.queue_ms for e in outside]), "-"))
    return rows


def idle_gaps(trace: Trace, top: int = 5) -> list[Gap]:
    """Find the longest stretches of the forward with an idle GPU.

    Returns:
        gaps: longest first, each with the step and CPU work that fill it.
    """
    gaps = sorted(cover(trace.gpu, trace.wall_ms).gaps(0.0, trace.wall_ms),
                  key=lambda g: g[0] - g[1])[:top]
    overlap = lambda span, a, b: min(span.start_ms + span.dur_ms, b) - max(span.start_ms, a)
    found = []
    for a, b in gaps:
        middle = (a + b) / 2
        around = [s for s in trace.steps if s.start_ms <= middle < s.start_ms + s.dur_ms]
        cpu = max(trace.cpu, key=lambda s: overlap(s, a, b), default=None)
        found.append(Gap(a, b, max(around, key=lambda s: s.start_ms).name if around else "",
                         cpu.name if cpu and overlap(cpu, a, b) >= (b - a) / 2 else ""))
    return found


def pct(part: float, whole: float) -> str:
    """Format a share as a whole percent."""
    return f"{100 * part / whole:.0f}%" if whole else "-"


def indent(path: str) -> str:
    """Show a step path as its last step, indented by its depth."""
    parts = path.split(SEP)
    return "  " * (len(parts) - 1) + parts[-1]


def overview(trace: Trace, top_gaps: int = 5) -> str:
    """Describe one trace: totals, a row per step and the longest idle gaps.

    Returns:
        text: the report.
    """
    s = summarize(trace)
    lines = [
        f"{trace.path}",
        f"forward {s.wall_ms:.2f} ms | GPU busy {s.busy_ms:.2f} ({pct(s.busy_ms, s.wall_ms)}) | "
        f"idle {s.wall_ms - s.busy_ms:.2f} ({pct(s.wall_ms - s.busy_ms, s.wall_ms)})",
        f"  compute {s.compute_ms:.2f} | comm {s.comm_ms:.2f} (hidden {s.hidden_ms:.2f}, "
        f"exposed {s.comm_ms - s.hidden_ms:.2f}) | copy {s.copy_ms:.2f}",
        f"  {s.events} GPU events on {s.streams} stream{'s' * (s.streams != 1)} | "
        f"a launch waits {s.queue_ms:.3f} ms on average",
        "",
        f"{'step':<38}{'calls':>6}{'wall':>9}{'gpu':>9}{'%fwd':>6}{'comm':>9}{'compute':>9}"
        f"{'idle':>6}{'queue':>8}  limit",
    ]
    for r in step_rows(trace):
        lines.append(
            f"{indent(r.path):<38}{r.calls:>6}{r.wall_ms:>9.2f}{r.gpu_ms:>9.2f}"
            f"{pct(r.gpu_ms, s.wall_ms):>6}{r.comm_ms:>9.2f}{r.compute_ms:>9.2f}{pct(r.idle_ms, r.wall_ms):>6}"
            f"{r.queue_ms:>8.3f}  {r.limit}"
        )
    lines += ["", "times in ms. wall: CPU-side time of the step, which includes waiting at a sync for",
              "earlier kernels. gpu, comm, compute: time the step's own GPU events run, and %fwd is gpu's",
              "share of the forward. idle: share of wall with no GPU event running. queue: mean wait",
              "of a launch. limit: comm, CPU (GPU waits for the CPU) or GPU (CPU waits for the GPU).",
              "", f"longest idle gaps (pass a gap's times to window):"]
    for g in idle_gaps(trace, top_gaps):
        lines.append(f"  {g.start_ms:9.2f} to {g.end_ms:9.2f}  ({g.end_ms - g.start_ms:.2f} ms)  "
                     f"step {g.step or '-'}, CPU in {g.cpu or '-'}")
    return "\n".join(lines)


def window(
    trace: Trace,
    start_ms: float,
    end_ms: float,
    stream: int | None = None,
    grep: str | None = None,
    min_ms: float = 0.0,
    cpu: bool = False,
    limit: int = 200,
) -> str:
    """List what happened between two times, in time order.

    GPU events always; CPU operations and CUDA calls with cpu=True. stream, grep and
    min_ms narrow the rows. At most limit rows are printed.

    Returns:
        text: the report.
    """
    hits = lambda e: e.start_ms < end_ms and e.start_ms + e.dur_ms > start_ms
    gpu = [e for e in trace.gpu if hits(e)]
    busy = Cover((e.start_ms, e.start_ms + e.dur_ms) for e in gpu).within(start_ms, end_ms)
    rows = [(e.start_ms, e.dur_ms, f"gpu{e.stream}", e.kind, f"{e.queue_ms:.3f}", e.name, e.step)
            for e in gpu if stream is None or e.stream == stream]
    if cpu and stream is None:
        rows += [(s.start_ms, s.dur_ms, "cpu", "cpu", "", s.name, "") for s in trace.cpu if hits(s)]
    rows = sorted(r for r in rows if r[1] >= min_ms and (not grep or re.search(grep, r[5], re.I)))

    lines = [
        f"{trace.path}",
        f"{start_ms:.2f} to {end_ms:.2f} ms ({end_ms - start_ms:.2f}): GPU busy {busy:.2f}, "
        f"idle {end_ms - start_ms - busy:.2f} | {len(gpu)} GPU events",
        "steps here:",
    ]
    lines += [f"  {s.start_ms:9.2f} to {s.start_ms + s.dur_ms:9.2f}  {s.name}"
              for s in trace.steps if hits(s)] or ["  none"]
    lines += ["", f"{'start':>10}{'dur':>9}  {'where':<6}{'kind':<8}{'queue':>7}  name  [step]"]
    for start, dur, where, kind, queue, name, step in rows[:limit]:
        lines.append(f"{start:>10.3f}{dur:>9.3f}  {where:<6}{kind:<8}{queue:>7}  {name}"
                     + (f"  [{step}]" if step else ""))
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more rows; narrow with --grep, --min-ms, --stream "
                     f"or a shorter window")
    return "\n".join(lines)


def kernels(trace: Trace, step: str | None = None, top: int = 20) -> str:
    """Rank the GPU events by total time, with the step and operation behind each.

    step keeps the events of that step path and of the steps inside it.

    Returns:
        text: the report.
    """
    events = [e for e in inside(trace)
              if step is None or e.step == step or e.step.startswith(step + SEP)]
    groups = defaultdict(list)
    for e in events:
        groups[e.name].append(e)
    total = sum(e.dur_ms for e in events)
    most = lambda values: Counter(values).most_common(1)[0][0]
    lines = [
        f"{trace.path}" + (f"  step {step}" if step else ""),
        f"{len(events)} GPU events, {len(groups)} names, {total:.2f} ms summed over streams",
        "",
        f"{'total':>9}{'share':>7}{'count':>7}{'avg':>8}  {'kind':<8}name  [main step]  (main operation)",
    ]
    ranked = sorted(groups.items(), key=lambda g: -sum(e.dur_ms for e in g[1]))
    for name, es in ranked[:top]:
        ms = sum(e.dur_ms for e in es)
        lines.append(f"{ms:>9.2f}{pct(ms, total):>7}{len(es):>7}{ms / len(es):>8.3f}  {es[0].kind:<8}{name}"
                     f"  [{most(e.step for e in es) or '-'}]  ({most(e.op for e in es) or '-'})")
    tiny = [e for e in events if e.dur_ms < TINY_MS]
    lines += ["", f"{len(tiny)} events under {TINY_MS * 1e3:.0f} us: {pct(len(tiny), len(events))} of the "
                  f"launches, {pct(sum(e.dur_ms for e in tiny), total)} of the GPU time"]
    return "\n".join(lines)


def compare(a: Trace, b: Trace, top: int = 8) -> str:
    """Put two traces side by side: totals, every step, and the kernels that changed most.

    Returns:
        text: the report.
    """
    sa, sb = summarize(a), summarize(b)
    row = lambda label, x, y: f"{label:<38}{x:>10.2f}{y:>10.2f}{y - x:>+10.2f}"
    lines = [f"A {a.path}", f"B {b.path}", "", f"{'ms':<38}{'A':>10}{'B':>10}{'B - A':>10}",
             row("forward", sa.wall_ms, sb.wall_ms),
             row("GPU idle", sa.wall_ms - sa.busy_ms, sb.wall_ms - sb.busy_ms),
             row("compute", sa.compute_ms, sb.compute_ms),
             row("comm", sa.comm_ms, sb.comm_ms),
             row("comm exposed", sa.comm_ms - sa.hidden_ms, sb.comm_ms - sb.hidden_ms),
             row("copy", sa.copy_ms, sb.copy_ms),
             "", f"{'step GPU ms':<38}{'A':>10}{'B':>10}{'B - A':>10}"]
    ra, rb = ({r.path: r for r in step_rows(t)} for t in (a, b))
    for path in dict.fromkeys([*ra, *rb]):
        if path != OUTSIDE:
            x, y = (rows[path].gpu_ms if path in rows else 0.0 for rows in (ra, rb))
            lines.append(row(indent(path), x, y) + ("" if path in ra and path in rb else
                                                    "  only in " + ("A" if path in ra else "B")))
    ka, kb = Counter(), Counter()
    for counter, trace in ((ka, a), (kb, b)):
        for e in inside(trace):
            counter[e.name] += e.dur_ms
    lines += ["", f"{'kernel ms, largest changes':<62}{'A':>10}{'B':>10}{'B - A':>10}"]
    for name in sorted({*ka, *kb}, key=lambda n: -abs(kb[n] - ka[n]))[:top]:
        lines.append(f"{name:<62}{ka[name]:>10.2f}{kb[name]:>10.2f}{kb[name] - ka[name]:>+10.2f}")
    return "\n".join(lines)


def ranks(directory: Path, mode: str, top: int = 8) -> str:
    """Compare one mode's traces of every rank in a directory.

    Returns:
        text: a row per rank, then the steps whose GPU time differs most between ranks.
    """
    pattern = re.sub(r"([*?[])", r"[\1]", mode) + "_rank*.json"
    files = {int(re.search(r"_rank(\d+)\.json$", f.name)[1]): f for f in directory.glob(pattern)}
    traces = {rank: load_trace(files[rank]) for rank in sorted(files)}
    lines = [f"{directory}  mode {mode}  ranks {sorted(traces)}", "",
             f"{'rank':>4}{'forward':>10}{'compute':>10}{'comm':>10}{'exposed':>10}{'idle':>10}"]
    walls = defaultdict(dict)
    for rank, trace in traces.items():
        s = summarize(trace)
        lines.append(f"{rank:>4}{s.wall_ms:>10.2f}{s.compute_ms:>10.2f}{s.comm_ms:>10.2f}"
                     f"{s.comm_ms - s.hidden_ms:>10.2f}{s.wall_ms - s.busy_ms:>10.2f}")
        for r in step_rows(trace):
            if r.path != OUTSIDE:
                walls[r.path][rank] = r.gpu_ms
    lines += ["", f"{'step GPU ms, largest spread':<38}{'min':>10}{'max':>10}{'spread':>10}  slowest rank"]
    spread = lambda path: max(walls[path].values()) - min(walls[path].values())
    for path in sorted(walls, key=spread, reverse=True)[:top]:
        by_rank = walls[path]
        lines.append(f"{path:<38}{min(by_rank.values()):>10.2f}{max(by_rank.values()):>10.2f}"
                     f"{spread(path):>10.2f}  {max(by_rank, key=by_rank.get)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and print the chosen report."""
    parser = argparse.ArgumentParser(prog="profile", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("overview", help="Where the forward's time went, per step, and its idle gaps")
    p.add_argument("trace", type=Path)
    p.add_argument("--gaps", type=int, default=5, help="Idle gaps to list (default 5)")
    p = sub.add_parser("window", help="Every event between two times")
    p.add_argument("trace", type=Path)
    p.add_argument("--start", type=float, required=True, help="ms from the forward's start")
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--stream", type=int, help="Only this GPU stream")
    p.add_argument("--grep", help="Only names that match this regular expression")
    p.add_argument("--min-ms", type=float, default=0.0, help="Only events at least this long")
    p.add_argument("--cpu", action="store_true", help="Also list PyTorch operations and CUDA calls")
    p.add_argument("--limit", type=int, default=200, help="Rows to print (default 200)")
    p = sub.add_parser("kernels", help="The kernels that cost the most")
    p.add_argument("trace", type=Path)
    p.add_argument("--step", help="Only this step path and the steps inside it")
    p.add_argument("--top", type=int, default=20)
    p = sub.add_parser("compare", help="Two traces side by side")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p = sub.add_parser("ranks", help="One mode's traces of every rank")
    p.add_argument("directory", type=Path)
    p.add_argument("mode")
    args = parser.parse_args(argv)

    if args.command == "overview":
        print(overview(load_trace(args.trace), args.gaps))
    elif args.command == "window":
        print(window(load_trace(args.trace), args.start, args.end, args.stream, args.grep,
                     args.min_ms, args.cpu, args.limit))
    elif args.command == "kernels":
        print(kernels(load_trace(args.trace), args.step, args.top))
    elif args.command == "compare":
        print(compare(load_trace(args.a), load_trace(args.b)))
    else:
        print(ranks(args.directory, args.mode))


if __name__ == "__main__":
    main()
