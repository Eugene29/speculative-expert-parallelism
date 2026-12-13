"""Read a torch-profiler trace into GPU events and labeled steps on one clock.

A trace is the Chrome JSON that torch.profiler exports: {mode}_rank{r}.json from
`combine_dispatch --trace` (one layer) or `ds_moe.py --profile torch` (the model). Both
have the same format. Times are milliseconds from the start of the `forward` span, or
from the first event when the trace has no such span.

A step is a `record_function` span, such as `plain/dispatch`. Steps nest, and a step's
path names the steps around it: `plain/dispatch > nccl:all_to_all`. Every GPU event
belongs to the step whose code launched it, found through the CUDA call that carries
the event's correlation id.

Usage:
    from tools_ai.trace import Cover, load_trace
    trace = load_trace("logs/.../traces/plain_rank0.json")
    busy = Cover((e.start_ms, e.start_ms + e.dur_ms) for e in trace.gpu)
"""
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

ROOT = "forward"
SEP = " > "
GPU_CATS = {"kernel": None, "gpu_memcpy": "copy", "gpu_memset": "copy"}
CPU_CATS = ("cpu_op", "cuda_runtime", "cuda_driver")
COMM_MARKS = ("ncclDevKernel", "deep_ep")


class GpuEvent(NamedTuple):
    """One kernel, memcpy or memset on the GPU."""

    name: str
    kind: str        # comm (NCCL and DeepEP kernels), copy (memcpy, memset) or compute
    stream: int
    start_ms: float
    dur_ms: float
    queue_ms: float  # wait between the CPU call that launched it returning and its start
    step: str        # path of the step that launched it, "" outside every step
    op: str          # PyTorch operation that launched it, "" when none is recorded


class Span(NamedTuple):
    """One stretch of CPU time: a labeled step, a PyTorch operation or a CUDA call."""

    name: str        # a step's path, or the operation's name
    start_ms: float
    dur_ms: float
    thread: int


class Trace(NamedTuple):
    """One forward of one mode on one rank."""

    path: Path
    wall_ms: float
    gpu: list[GpuEvent]  # by start time
    steps: list[Span]    # by start time
    cpu: list[Span]      # PyTorch operations and CUDA calls, by start time


class Cover:
    """A set of time intervals, merged, with fast overlap queries."""

    def __init__(self, intervals: Iterable[tuple[float, float]]) -> None:
        self.starts, self.ends = [], []
        for start, end in sorted(intervals):
            if self.ends and start <= self.ends[-1]:
                self.ends[-1] = max(self.ends[-1], end)
            else:
                self.starts.append(start)
                self.ends.append(end)
        self.before = [0.0, *accumulate(e - s for s, e in zip(self.starts, self.ends))]

    def total(self) -> float:
        """Return the covered time."""
        return self.before[-1]

    def within(self, start: float, end: float) -> float:
        """Return the covered time inside [start, end]."""
        lo, hi = bisect_right(self.ends, start), bisect_left(self.starts, end)
        if lo >= hi:
            return 0.0
        inner = self.before[hi] - self.before[lo]
        return inner - max(start - self.starts[lo], 0) - max(self.ends[hi - 1] - end, 0)

    def overlap(self, other: "Cover") -> float:
        """Return the time both covers hold."""
        return sum(other.within(s, e) for s, e in zip(self.starts, self.ends))

    def gaps(self, start: float, end: float) -> list[tuple[float, float]]:
        """Return the uncovered stretches of [start, end], in time order."""
        edges = [start]
        for s, e in zip(self.starts, self.ends):
            if e > start and s < end:
                edges += [max(s, start), min(e, end)]
        edges.append(end)
        return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b > a]


def short(name: str) -> str:
    """Shorten a C++ kernel name to the part that tells kernels apart, at most 60 characters."""
    for prefix in ("void ", "at::native::", "(anonymous namespace)::"):
        name = name.replace(prefix, "")
    return name[:60]


def step_paths(spans: list[Span]) -> list[Span]:
    """Rename one thread's step spans to their paths, dropping the root span.

    Returns:
        steps: the spans with name set to the path, outermost step first.
    """
    steps, stack = [], []
    for span in sorted(spans, key=lambda s: (s.start_ms, -s.dur_ms)):
        while stack and stack[-1].start_ms + stack[-1].dur_ms <= span.start_ms:
            stack.pop()
        stack.append(span)
        names = [s.name for s in stack if s.name != ROOT]
        if span.name != ROOT:
            steps.append(span._replace(name=SEP.join(names)))
    return steps


def steps_at(steps: list[Span], times: list[float]) -> list[str]:
    """Find the innermost step of one thread at each time. Both lists are in time order.

    Returns:
        paths: the step's path at each time, "" outside every step.
    """
    paths, stack, i = [], [], 0
    for t in times:
        while i < len(steps) and steps[i].start_ms <= t:
            while stack and stack[-1].start_ms + stack[-1].dur_ms <= steps[i].start_ms:
                stack.pop()
            stack.append(steps[i])
            i += 1
        while stack and stack[-1].start_ms + stack[-1].dur_ms <= t:
            stack.pop()
        paths.append(stack[-1].name if stack else "")
    return paths


def load_trace(path: str | Path) -> Trace:
    """Read one trace file.

    Returns:
        trace: its GPU events, steps and CPU spans, in milliseconds from the forward's start.
    """
    with open(path) as file:
        raw = [e for e in json.load(file)["traceEvents"] if e.get("ph") == "X"]
    labels = [e for e in raw if e.get("cat") == "user_annotation"]
    gpu_raw = [e for e in raw if e.get("cat") in GPU_CATS]
    root = next((e for e in labels if e["name"] == ROOT), None)
    zero = root["ts"] if root else min(e["ts"] for e in labels + gpu_raw)
    end = root["ts"] + root["dur"] if root else max(e["ts"] + e["dur"] for e in labels + gpu_raw)
    span = lambda e: Span(e["name"], (e["ts"] - zero) / 1e3, e["dur"] / 1e3, e["tid"])

    by_thread = defaultdict(list)
    for e in labels:
        by_thread[e["tid"]].append(span(e))
    steps = {thread: step_paths(spans) for thread, spans in by_thread.items()}

    # The CUDA call with an event's correlation id is the launch of that event.
    launches = {e["args"]["correlation"]: e for e in raw if e.get("cat") in CPU_CATS[1:]}
    ops = {e["args"]["External id"]: e["name"] for e in raw if e.get("cat") == "cpu_op"}
    launched = defaultdict(list)
    for e in gpu_raw:
        launch = launches.get(e["args"]["correlation"])
        if launch:
            launched[launch["tid"]].append((launch["ts"], e["args"]["correlation"]))
    step_of = {}
    for thread, calls in launched.items():
        calls.sort()
        paths = steps_at(steps.get(thread, []), [(ts - zero) / 1e3 for ts, _ in calls])
        step_of.update(zip((correlation for _, correlation in calls), paths))

    gpu = []
    for e in gpu_raw:
        correlation = e["args"]["correlation"]
        launch = launches.get(correlation)
        comm = any(mark in e["name"] for mark in COMM_MARKS)
        gpu.append(GpuEvent(
            name=short(e["name"]),
            kind=GPU_CATS[e["cat"]] or ("comm" if comm else "compute"),
            stream=e["args"]["stream"],
            start_ms=(e["ts"] - zero) / 1e3,
            dur_ms=e["dur"] / 1e3,
            queue_ms=max(e["ts"] - launch["ts"] - launch["dur"], 0) / 1e3 if launch else 0.0,
            step=step_of.get(correlation, ""),
            op=ops.get(e["args"].get("External id"), ""),
        ))
    by_start = lambda events: sorted(events, key=lambda e: e.start_ms)
    return Trace(
        path=Path(path),
        wall_ms=(end - zero) / 1e3,
        gpu=by_start(gpu),
        steps=by_start(s for spans in steps.values() for s in spans),
        cpu=by_start(span(e) for e in raw if e.get("cat") in CPU_CATS),
    )
