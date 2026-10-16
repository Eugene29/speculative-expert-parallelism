"""Stock DeepSpeed AutoEP EP8 latency sweep (reference for exp 3/4).

Usage (srun, 8 ranks): python scripts/ds_baseline.py [--compile] [--tokens 4096 512 64 8]
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

if "RANK" not in os.environ:
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
rank = int(os.environ["RANK"])
logs = Path(os.environ.get("LOGS", "logs/local"))
MODEL = "/pscratch/sd/e/eku/spec_ep/models/Qwen3.6-35B-A3B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 512, 64, 8])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    model = Qwen3_5MoeForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=None,
                                                  attn_implementation="sdpa")
    model.config.use_cache = False
    cfg = json.load(open("configs/qwen_ep8.json"))
    engine, *_ = deepspeed.initialize(model=model, config=cfg)
    engine.eval()
    if args.compile:
        engine.compile()
    dev = engine.device

    tok = AutoTokenizer.from_pretrained(MODEL)
    text = " ".join(Path("data/long_text.txt").read_text(encoding="utf-8").split())
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids

    out = open(logs / "results.jsonl", "a") if rank == 0 else None
    for T in args.tokens:
        x = ids[:, rank * T:(rank + 1) * T].to(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        lat = []
        with torch.inference_mode():
            for it in range(args.iters + 2):
                torch.cuda.synchronize(dev)
                dist.barrier()
                t = time.perf_counter()
                engine(input_ids=x, use_cache=False)
                torch.cuda.synchronize(dev)
                dt = torch.tensor([time.perf_counter() - t], device=dev)
                dist.all_reduce(dt, op=dist.ReduceOp.MAX)
                if it >= 2:
                    lat.append(dt.item() * 1e3)
        peak = torch.tensor([torch.cuda.max_memory_allocated(dev) / 2**30], device=dev)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        rec = dict(mode="deepspeed_autoep_ep8" + ("_compiled" if args.compile else "_eager"),
                   tokens_per_gpu=T, lat_ms_median=statistics.median(lat), lat_ms_all=lat,
                   peak_mem_gib=peak.item())
        if out:
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n")
            out.flush()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
