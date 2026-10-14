"""Per-rank PyTorch profiles and their merge into a single trace with one row group per GPU."""

import gzip
import json
from contextlib import contextmanager

import deepspeed.comm as dist
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

SYNC_MARK = "specep/sync"
STAGE_PREFIXES = ("autoep/", "specep/")

# Categories of the Chrome trace written by the PyTorch profiler.
GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation"}
KEPT_CPU_CATEGORIES = {"user_annotation"}
KEPT_CPU_OP_SUBSTRINGS = ("alltoall", "all_to_all", "nccl", "barrier")
MIN_CPU_OP_US = 200  # other CPU ops are kept only when long enough to be visible


@contextmanager
def profiled(region: str):
    """Profile the enclosed block on this rank.

    A barrier-aligned marker is emitted first; merge_traces() lines the ranks up on it, which
    removes clock offsets between nodes (the residual error is the barrier's own exit jitter).
    """
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        dist.barrier()
        with record_function(SYNC_MARK):
            pass
        with record_function(region):
            yield prof
            torch.cuda.synchronize()


def stage_table(prof, region: str) -> dict:
    """``{stage: {calls, cpu_ms, cuda_ms}}`` for the region and every AutoEP stage inside it.

    Only CPU-side ranges are reported: cpu_ms is wall time spent inside the range and cuda_ms is
    the time of the kernels launched from it.
    """
    table = {}
    for event in prof.key_averages():
        if event.device_type != DeviceType.CPU:
            continue
        if event.key == region or (event.key.startswith(STAGE_PREFIXES) and event.key != SYNC_MARK):
            table[event.key] = {
                "calls": event.count,
                "cpu_ms": event.cpu_time_total / 1e3,
                "cuda_ms": event.device_time_total / 1e3,
            }
    return table


def op_tables(prof, row_limit: int = 30) -> str:
    events = prof.key_averages()
    return ("== top ops by CUDA time ==\n" + events.table(sort_by="cuda_time_total", row_limit=row_limit) +
            "\n\n== top ops by self CPU time ==\n" + events.table(sort_by="self_cpu_time_total", row_limit=row_limit))


def _keep(event: dict) -> bool:
    if event.get("ph") != "X":
        return False
    category = event.get("cat", "")
    if category in GPU_CATEGORIES or category in KEPT_CPU_CATEGORIES:
        return True
    if category == "cpu_op":
        name = event.get("name", "").lower()
        return event.get("dur", 0) >= MIN_CPU_OP_US or any(s in name for s in KEPT_CPU_OP_SUBSTRINGS)
    return False


def merge_traces(paths_and_labels: list[tuple[str, str]], out_path: str) -> dict:
    """Merge per-rank Chrome traces into one file that Perfetto shows as a CPU and a GPU row per rank.

    Events are thinned to stage ranges, GPU kernels/memcpys, collectives and long CPU ops so that
    eight ranks stay loadable. Timestamps are shifted so every rank's sync marker is at t=0.
    Returns the number of events kept per rank.
    """
    merged, kept = [], {}
    for rank, (path, label) in enumerate(paths_and_labels):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            events = json.load(f)["traceEvents"]
        marks = [e for e in events if e.get("name") == SYNC_MARK and e.get("cat") == "user_annotation"]
        if not marks:
            raise ValueError(f"{path} has no {SYNC_MARK} marker")
        origin = marks[0]["ts"]

        cpu_pid, gpu_pid = 2 * rank, 2 * rank + 1
        for pid, name in ((cpu_pid, f"{label} CPU"), (gpu_pid, f"{label} GPU")):
            merged.append({"ph": "M", "name": "process_name", "pid": pid, "tid": 0, "args": {"name": name}})
            merged.append({"ph": "M", "name": "process_sort_index", "pid": pid, "tid": 0, "args": {"sort_index": pid}})
        count = 0
        for event in events:
            if not _keep(event) or event["ts"] < origin:
                continue
            is_gpu = event["cat"] in GPU_CATEGORIES
            merged.append({
                "ph": "X",
                "name": event["name"],
                "cat": event["cat"],
                "pid": gpu_pid if is_gpu else cpu_pid,
                "tid": event.get("tid", 0),
                "ts": event["ts"] - origin,
                "dur": event.get("dur", 0),
            })
            count += 1
        kept[label] = count

    opener = gzip.open if out_path.endswith(".gz") else open
    with opener(out_path, "wt") as f:
        json.dump({"traceEvents": merged, "displayTimeUnit": "ms"}, f)
    return kept
