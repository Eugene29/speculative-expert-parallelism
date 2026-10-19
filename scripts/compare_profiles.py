"""Compare torch-profiler traces of ds_moe.py runs that used different EP backends.

Usage:
    python scripts/compare_profiles.py logs/comm_<ts> /path/to/logs/tutel_<ts> ...

For each run directory, sums the autoep/* ranges over all MoE layers of the profiled
forward and reports the mean (and max) over ranks, in ms. GPU ranges span the first to
the last kernel launched inside the CPU range, so they include GPU idle gaps within it.
The first run is the reference for the output check (argmax agreement, max-logit diff).
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

REGIONS = ["forward", "autoep/moe_layer", "autoep/router", "autoep/split_plan",
           "autoep/dispatch_a2a", "autoep/experts", "autoep/combine_a2a"]


def kernel_family(name):
    if "nccl" in name.lower():
        return "nccl"
    if "deep_ep" in name:
        return "deep_ep"
    if "tutel" in name.lower() or name.startswith(("execute_", "template_")):
        return "tutel"
    return "other"


def summarize_rank(trace_path):
    events = json.loads(trace_path.read_text())["traceEvents"]
    cpu = defaultdict(float)
    gpu = defaultdict(float)
    kernels = defaultdict(float)
    for e in events:
        cat, name, dur = e.get("cat"), e.get("name", ""), e.get("dur", 0) / 1e3
        if cat == "user_annotation" and name in REGIONS:
            cpu[name] += dur
        elif cat == "gpu_user_annotation" and name in REGIONS:
            gpu[name] += dur
        elif cat == "kernel":
            kernels[kernel_family(name)] += dur
    return cpu, gpu, kernels


def latencies(run_dir):
    log = run_dir / "run.log"
    if not log.exists():
        return []
    return [float(x) * 1e3 for x in re.findall(r"\] dur: ([0-9.]+)", log.read_text())]


def fmt(values):
    if not values:
        return "-"
    return f"{mean(values):8.2f} ({max(values):7.2f})"


def compare_outputs(ref_dir, run_dir):
    import torch
    agree, diffs = [], []
    for ref_path in sorted(ref_dir.glob("fingerprint_rank*.pt")):
        path = run_dir / ref_path.name
        if not path.exists():
            return "  output check: no fingerprint"
        ref, cur = torch.load(ref_path), torch.load(path)
        agree.append((ref["ids"] == cur["ids"]).float().mean().item())
        diffs.append((ref["vals"] - cur["vals"]).abs().max().item())
    if not agree:
        return "  output check: reference has no fingerprint"
    return (f"  output check vs {ref_dir.name}: argmax agreement {100 * min(agree):.2f}% (worst rank), "
            f"max |max-logit diff| {max(diffs):.4f}")


def main(run_dirs):
    ref_dir = Path(run_dirs[0])
    for run_dir in map(Path, run_dirs):
        traces = sorted((run_dir / "profile").glob("trace_rank*.json"))
        if not traces:
            print(f"{run_dir}: no traces")
            continue
        ranks = [summarize_rank(t) for t in traces]
        print(f"\n=== {run_dir}  ({len(traces)} ranks)  mean (max) over ranks, ms")
        if run_dir != ref_dir:
            print(compare_outputs(ref_dir, run_dir))
        lat = latencies(run_dir)
        if lat:
            print(f"  wall-clock forward, unprofiled ({len(lat)} samples): mean {mean(lat):.1f}  min {min(lat):.1f}")
        print(f"  {'region':<22}{'CPU range':>20}{'GPU range':>20}")
        for region in REGIONS:
            cpu_vals = [r[0][region] for r in ranks if region in r[0]]
            gpu_vals = [r[1][region] for r in ranks if region in r[1]]
            print(f"  {region:<22}{fmt(cpu_vals):>20}{fmt(gpu_vals):>20}")
        print(f"  {'kernel time by family':<22}")
        for family in ["nccl", "deep_ep", "tutel", "other"]:
            vals = [r[2][family] for r in ranks if family in r[2]]
            if vals:
                print(f"    {family:<20}{fmt(vals):>20}")


if __name__ == "__main__":
    main(sys.argv[1:])
