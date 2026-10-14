"""
Microbenchmarks behind the cost model: what does it cost to move tokens versus moving experts?

    a2a       all_to_all_single of [n, hidden] bf16 rows over all ranks, for n from a decode step
              to a training batch, plus the small int32 count exchange AutoEP does per layer.
    a2a_pair  the same between two ranks on one node and two ranks on different nodes
              (only with more than one node), to separate intra- from inter-node cost.
    load      copying k experts host -> GPU from pageable and pinned memory, and GPU -> GPU.
    overlap   whether an expert copy on a side stream slows down compute on the main stream.

No model is loaded. Launch with scripts/slurm/launch.sh; writes microbench_w{world}.json.
"""

import argparse
import json
import os
import statistics
import time

import deepspeed.comm as dist
import torch

from specep.runtime import init_distributed

HIDDEN, FFN = 2048, 512  # Qwen3.6-35B-A3B expert shape: w1, w3 [FFN, HIDDEN] and w2 [HIDDEN, FFN]
EXPERT_BYTES = 3 * HIDDEN * FFN * 2


def median_time(fn, iters: int, warmup: int = 3) -> float:
    times = []
    for i in range(warmup + iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return statistics.median(times)


def bench_a2a(group, group_size: int, rows_list, iters: int) -> list[dict]:
    """Every rank sends ``rows`` rows in total, split evenly over the group."""
    out = []
    counts_in = torch.zeros(256, dtype=torch.int32, device="cuda")
    counts_out = torch.empty_like(counts_in)
    seconds = median_time(lambda: dist.all_to_all_single(counts_out, counts_in, group=group), iters)
    out.append({"payload": "counts[256] int32", "rows": 0, "bytes": 1024, "seconds": seconds})
    for rows in rows_list:
        rows -= rows % group_size
        splits = [rows // group_size] * group_size
        x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        y = torch.empty_like(x)
        seconds = median_time(
            lambda: dist.all_to_all_single(y, x, output_split_sizes=splits, input_split_sizes=splits, group=group),
            iters)
        out.append({"payload": "tokens bf16", "rows": rows, "bytes": x.numel() * 2, "seconds": seconds})
    return out


def expert_block(k: int, device, pin: bool = False) -> torch.Tensor:
    """Storage equivalent to k experts."""
    block = torch.randn(k, 3 * HIDDEN * FFN, dtype=torch.bfloat16, device=device)
    return block.pin_memory() if pin else block


def bench_load(iters: int) -> list[dict]:
    out = []
    for k in (1, 8, 32):
        dst = torch.empty(k, 3 * HIDDEN * FFN, dtype=torch.bfloat16, device="cuda")
        sources = {"host pageable -> gpu": expert_block(k, "cpu"), "host pinned -> gpu": expert_block(k, "cpu", True)}
        if torch.cuda.device_count() > 1:
            other = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
            sources["gpu -> gpu (same node)"] = expert_block(k, f"cuda:{other}")
        for name, src in sources.items():
            seconds = median_time(lambda: dst.copy_(src), iters)
            out.append({"path": name, "experts": k, "bytes": k * EXPERT_BYTES, "seconds": seconds})
    return out


def bench_overlap(iters: int) -> dict:
    """Compute on the default stream while 8 experts per iteration arrive on a side stream."""
    a = torch.randn(8192, HIDDEN, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(HIDDEN, HIDDEN, dtype=torch.bfloat16, device="cuda")
    src = expert_block(8, "cpu", pin=True)
    dst = torch.empty_like(src, device="cuda")
    side = torch.cuda.Stream()

    def compute():
        for _ in range(20):
            a @ b

    def compute_with_copy():
        with torch.cuda.stream(side):
            dst.copy_(src, non_blocking=True)
        compute()
        side.synchronize()

    return {
        "compute_alone_s": median_time(compute, iters),
        "copy_alone_s": median_time(lambda: dst.copy_(src), iters),
        "compute_with_copy_s": median_time(compute_with_copy, iters),
        "copied_bytes": 8 * EXPERT_BYTES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--tasks-per-node", type=int, default=4)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rows", type=int, nargs="+", default=[8, 64, 512, 4096, 32768, 131072])
    args = parser.parse_args()

    rank, world_size = init_distributed()
    result = {"world_size": world_size, "tasks_per_node": args.tasks_per_node, "rank": rank}

    dist.barrier()
    result["a2a"] = bench_a2a(None, world_size, args.rows, args.iters)

    # Pair groups must be created by every rank, in the same order.
    if world_size > args.tasks_per_node:
        import torch.distributed as torch_dist
        pairs = {"intra-node": [0, 1], "inter-node": [0, args.tasks_per_node]}
        for name, ranks in pairs.items():
            group = torch_dist.new_group(ranks)
            dist.barrier()
            if rank in ranks:
                result[f"a2a_pair {name}"] = bench_a2a(group, 2, args.rows, args.iters)
            dist.barrier()

    # Single-rank measurements: everyone else waits at the barrier so the node is otherwise idle.
    dist.barrier()
    if rank == 0:
        result["load"] = bench_load(args.iters)
        result["overlap"] = bench_overlap(args.iters)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, f"microbench_w{world_size}.json"), "w") as f:
            json.dump(result, f, indent=1)
        for section in ("a2a", "a2a_pair intra-node", "a2a_pair inter-node", "load"):
            for row in result.get(section, []):
                label = row.get("payload") or f"{row['path']} x{row['experts']}"
                print(f"{section:20s} {label:28s} rows={row.get('rows', '-')!s:>7} {row['bytes'] / 2**20:9.2f} MiB "
                      f"{row['seconds'] * 1e6:10.0f} us  {row['bytes'] / row['seconds'] / 2**30:6.2f} GiB/s")
        print("overlap", result["overlap"])
    dist.barrier()


if __name__ == "__main__":
    main()
