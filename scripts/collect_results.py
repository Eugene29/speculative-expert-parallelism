"""
One markdown table over every bench_ep.py run in a results directory, with the speedup of each
expert-cache run over the plain AutoEP run of the same workload, node count and data sharding.
"""

import argparse
import glob
import json
import os
import statistics

from summarize_run import load_results, local_fraction


def describe(run_dir: str) -> dict | None:
    results = load_results(run_dir)
    if not results:
        return None
    first = results[0]
    swaps = [r["swaps_per_layer_call"] for r in results if "swaps_per_layer_call" in r]
    return {
        "run": os.path.basename(os.path.normpath(run_dir)),
        "ranks": first["world_size"],
        "workload": f"{first['mode']} {first['tokens_per_unit']} tok/rank/step",
        "sharding": first["sharding"],
        "slots": first.get("cache_slots", 0),
        "policy": first.get("cache_policy") or "-",
        "tok_s": sum(r["tokens_per_s"] for r in results),
        "local": statistics.mean(local_fraction(r) for r in results),
        "ep_size": first["ep_size"],
        "swaps": statistics.mean(swaps) if swaps else None,
        "gpu_gib": max(r["gpu_gib"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir")
    args = parser.parse_args()

    rows = [d for d in map(describe, sorted(glob.glob(os.path.join(args.results_dir, "*/")))) if d]
    baseline = {(r["ranks"], r["workload"], r["sharding"]): r["tok_s"] for r in rows if not r["slots"]}
    # tok/s total counts every rank's own sequences, so runs with different rank counts are comparable.
    rows.sort(key=lambda r: (r["workload"], r["ranks"], r["sharding"], r["slots"], r["policy"], r["run"]))

    print("| workload | ranks | EP size | shards | cache slots | policy | tok/s total | vs no cache | served locally "
          "| swaps/layer/step | GiB/GPU | run |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        base = baseline.get((r["ranks"], r["workload"], r["sharding"]))
        speedup = f"{r['tok_s'] / base:.2f}x" if base and r["slots"] else "-"
        swaps = f"{r['swaps']:.1f}" if r["swaps"] is not None else "-"
        print(f"| {r['workload']} | {r['ranks']} | {r['ep_size'] or 'stock HF'} | {r['sharding']} | {r['slots']} | {r['policy']} | "
              f"{r['tok_s']:.0f} | {speedup} | {r['local']:.1%} | {swaps} | {r['gpu_gib']:.1f} | `{r['run']}` |")


if __name__ == "__main__":
    main()
