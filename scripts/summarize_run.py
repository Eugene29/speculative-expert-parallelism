"""
Aggregate the per-rank outputs of scripts/bench_ep.py for one or more run directories.

For each run this prints (and writes to summary.md) the throughput per rank and in total, the
time per AutoEP stage across ranks, and how many routed tokens stayed on their source rank, and
merges the per-rank profiler traces into trace_merged.json.gz: one CPU row and one GPU row per
rank, time-aligned. Open that file at https://ui.perfetto.dev.
"""

import argparse
import glob
import json
import os
import statistics

import numpy as np

from specep.profiling import merge_traces


def load_results(run_dir: str) -> list[dict]:
    paths = glob.glob(os.path.join(run_dir, "result_rank*.json"))
    results = [json.load(open(p)) for p in paths]
    return sorted(results, key=lambda r: r["rank"])


def local_fraction(result: dict) -> float:
    """Share of this rank's expert assignments computed on this rank (home experts plus cached copies)."""
    if "served" in result:
        from_cache, from_home, from_remote = result["served"]
        return (from_cache + from_home) / (from_cache + from_home + from_remote)
    counts = np.array(result["expert_counts"])  # [L, E]
    if not result["ep_size"]:
        return 1.0  # stock HF model: every expert is local
    per_rank = counts.shape[1] // result["ep_size"]
    home = result["rank"] % result["ep_size"]
    return counts[:, home * per_rank:(home + 1) * per_rank].sum() / counts.sum()


def summarize(run_dir: str) -> str:
    results = load_results(run_dir)
    first = results[0]
    unit = "token" if first["mode"] == "decode" else "batch"
    rates = [r["tokens_per_s"] for r in results]
    lines = [
        f"## {first['tag']}",
        "",
        f"{first['world_size']} ranks, ep_size {first['ep_size']}, {first['mode']}, "
        f"{first['tokens_per_unit']} tokens per rank per {unit}, "
        f"{first.get('cache_slots', 0)} cached experts per layer, peak {max(r['gpu_gib'] for r in results):.1f} GiB/GPU",
        "",
        f"- throughput: **{sum(rates):.1f} tok/s total**, {statistics.mean(rates):.1f} per rank "
        f"(min {min(rates):.1f}, max {max(rates):.1f})",
        f"- assignments served on the source rank: {statistics.mean(local_fraction(r) for r in results):.1%}",
    ]
    if first["mode"] == "decode":
        lines.append(f"- prefill + first token: {statistics.mean(statistics.median(r['first_unit_s']) for r in results):.3f} s")

    if "stages" in first:
        units = first["profile_units"]
        lines += ["", f"Profiled pass, ms per {unit} (mean over ranks, [min, max]); "
                  "cpu = wall time inside the range, cuda = kernels launched from it:", "",
                  "| stage | calls | cpu ms | cuda ms |", "|---|---|---|---|"]  # yapf: disable
        for stage in sorted(first["stages"], key=lambda s: -first["stages"][s]["cpu_ms"]):
            rows = [r["stages"][stage] for r in results if stage in r["stages"]]
            cpu = [row["cpu_ms"] / units for row in rows]
            cuda = [row["cuda_ms"] / units for row in rows]
            lines.append(f"| {stage} | {rows[0]['calls'] / units:g} | {statistics.mean(cpu):.2f} "
                         f"[{min(cpu):.2f}, {max(cpu):.2f}] | {statistics.mean(cuda):.2f} "
                         f"[{min(cuda):.2f}, {max(cuda):.2f}] |")

    traces = [(os.path.join(run_dir, f"trace_rank{r['rank']}.json.gz"), r["label"]) for r in results]
    if all(os.path.exists(path) for path, _ in traces):
        merged = os.path.join(run_dir, "trace_merged.json.gz")
        kept = merge_traces(traces, merged)
        lines += ["", f"Merged trace: `{merged}` ({os.path.getsize(merged) / 2**20:.1f} MB, "
                  f"{sum(kept.values())} events)"]  # yapf: disable
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        if not load_results(run_dir):
            print(f"skipping {run_dir}: no result files (run did not finish)")
            continue
        text = summarize(run_dir)
        with open(os.path.join(run_dir, "summary.md"), "w") as f:
            f.write(text)
        print(text)


if __name__ == "__main__":
    main()
