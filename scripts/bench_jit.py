"""Exp 3/4: speculative JIT expert loading vs. EP8 all-to-all, 2 nodes x 4 GPUs.

Usage (srun, 8 ranks): python scripts/bench_jit.py [--tokens 4096 512 64 8] [--iters 5]
Writes $LOGS/results.jsonl (rank 0) and per-mode logits checks.
"""
import argparse
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jitep.moe import EPR, Runtime, install  # noqa: E402

if "RANK" not in os.environ:
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
logs = Path(os.environ.get("LOGS", "logs/local"))
MODEL = "/pscratch/sd/e/eku/spec_ep/models/Qwen3.6-35B-A3B"
EXPERT_BYTES = 3 * 512 * 2048 * 2


def print0(*a):
    if rank == 0:
        print(*a, flush=True)


def get_ids(tok, T, dev):
    text = " ".join(Path("data/long_text.txt").read_text(encoding="utf-8").split())
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
    return [ids[:, rank * t:(rank + 1) * t].to(dev) for t in T]


@torch.inference_mode()
def debug_layers(model, rt, ids, dev):
    """Feed identical captured MoE inputs to every layer under each mode and compare."""
    caps = {}
    hooks = [m.register_forward_hook(lambda m, i, o, L=L: caps.__setitem__(L, i[0].clone()))
             for L, m in enumerate(rt.moes)]
    rt.mode = "a2a"
    rt.begin_forward()
    model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    outs = {}
    for mode in ["a2a", "a2a", "resident", "resident"]:
        rt.mode = mode
        for m in rt.moes:
            m.make_resident(mode == "resident")
        outs.setdefault(mode, []).append([rt.moes[L](caps[L]) for L in range(len(rt.moes))])
    for L in range(len(rt.moes)):
        a0, a1 = outs["a2a"]
        r0, r1 = outs["resident"]
        v = torch.tensor([(a0[L] - a1[L]).abs().max(), (r0[L] - r1[L]).abs().max(),
                          (a0[L] - r0[L]).abs().max()], device=dev).float()
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        print0(f"L{L:02d} a2a-rerun {v[0]:.3g} res-rerun {v[1]:.3g} a2a-vs-res {v[2]:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 512, 64, 8])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--modes", nargs="+",
                    default=["a2a", "cpu:mid", "cpu:out", "remote:mid", "remote:out", "resident"])
    args = ap.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)

    from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM
    t0 = time.time()
    model = Qwen3_5MoeForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=None,
                                                  attn_implementation="sdpa")
    model.config.use_cache = False
    model.eval()
    n_layers = model.config.num_hidden_layers
    # keep layer 3's original block for an exact single-layer reference check on rank 0
    ref_block = copy.deepcopy(model.model.layers[3].mlp) if rank == 0 else None

    rt = Runtime(rank, world, dev, n_layers)
    install(model, rt)
    model.to(dev)
    print0(f"loaded + installed in {time.time() - t0:.0f}s")
    ids_all = get_ids(AutoTokenizer.from_pretrained(MODEL), args.tokens, dev)

    if rank == 0:
        ref_block.to(dev)
    cap = {}
    rt.moes[3].register_forward_hook(lambda m, i, o: cap.update(x=i[0].detach(), y=o.detach()))

    def layer_check():
        """Layer 3 MoE output of the last forward vs. the original HF block on the same input."""
        if rank != 0:
            return None
        with torch.inference_mode():
            ref = ref_block(cap["x"])
        return (ref.float() - cap["y"].float()).abs().max().item() / ref.float().abs().max().item()

    if os.environ.get("DEBUG_LAYERS"):
        debug_layers(model, rt, ids_all[0], dev)
        dist.destroy_process_group()
        return

    refs = {}
    out = open(logs / "results.jsonl", "a") if rank == 0 else None
    for spec in args.modes:
        mode, _, pred = spec.partition(":")
        rt.mode, rt.predict = mode, pred or "mid"
        for m in rt.moes:
            m.make_resident(mode == "resident")
        torch.cuda.empty_cache()
        for T, ids in zip(args.tokens, ids_all):
            torch.cuda.reset_peak_memory_stats(dev)
            lat = []
            with torch.inference_mode():
                for it in range(args.iters + 2):
                    rt.reset_stats()
                    rt.begin_forward()
                    torch.cuda.synchronize(dev)
                    dist.barrier()
                    t = time.perf_counter()
                    logits = model(input_ids=ids, use_cache=False).logits
                    torch.cuda.synchronize(dev)
                    dt = torch.tensor([time.perf_counter() - t], device=dev)
                    dist.all_reduce(dt, op=dist.ReduceOp.MAX)
                    rt.flush_timing()
                    if it >= 2:
                        lat.append(dt.item() * 1e3)
            # per-forward stats of last iteration, summed over ranks
            keys = ["prefetched", "needed", "hit", "missed", "miss_layers", "miss_ms", "a2a_internode_tokens"]
            st = torch.tensor([rt.stats[k] for k in keys], device=dev, dtype=torch.float64)
            dist.all_reduce(st)
            st = dict(zip(keys, st.tolist()))
            peak = torch.tensor([torch.cuda.max_memory_allocated(dev) / 2**30], device=dev)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)

            # correctness vs. a2a logits (last 32 positions + argmax over all positions)
            lc = layer_check()
            tail, am = logits[0, -32:].float(), logits[0].argmax(-1)
            # run-to-run determinism within this mode
            with torch.inference_mode():
                rt.begin_forward()
                am2 = model(input_ids=ids, use_cache=False).logits[0].argmax(-1)
                rt.flush_timing()
            self_agree = torch.tensor([(am == am2).float().mean().item()], device=dev)
            dist.all_reduce(self_agree, op=dist.ReduceOp.MIN)
            if mode == "a2a":
                refs[T] = (tail, am)
                diff, agree = 0.0, 1.0
            else:
                diff = (tail - refs[T][0]).abs().max().item()
                agree = (am == refs[T][1]).float().mean().item()
            dd = torch.tensor([diff, agree], device=dev)
            dist.all_reduce(dd, op=dist.ReduceOp.MIN)
            diffmax = torch.tensor([diff], device=dev)
            dist.all_reduce(diffmax, op=dist.ReduceOp.MAX)

            rec = dict(mode=mode, predict=pred or "-", tokens_per_gpu=T,
                       lat_ms_median=statistics.median(lat), lat_ms_all=lat,
                       peak_mem_gib=peak.item(),
                       hit_rate=st["hit"] / st["needed"] if st["needed"] else None,
                       precision=st["hit"] / st["prefetched"] if st["prefetched"] else None,
                       experts_prefetched=st["prefetched"], experts_needed=st["needed"],
                       experts_missed=st["missed"], miss_ms_sum_over_ranks=st["miss_ms"],
                       weight_GB_moved=(st["prefetched"] + st["missed"]) * EXPERT_BYTES / 1e9,
                       a2a_internode_GB=st["a2a_internode_tokens"] * 2048 * 2 / 1e9,
                       logits_maxdiff_vs_a2a=diffmax.item(), argmax_agree_vs_a2a=dd[1].item(),
                       argmax_agree_rerun=self_agree.item(), layer3_relerr_vs_hf_rank0=lc)
            print0(json.dumps(rec))
            if out:
                out.write(json.dumps(rec) + "\n")
                out.flush()
            del logits
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
