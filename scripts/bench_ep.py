"""
Benchmark, profile and trace DeepSpeed AutoEP inference for Qwen3.6-35B-A3B (text only).

Two workloads:
    decode   batched greedy generation of a fixed number of tokens (latency-bound, tiny MoE batches)
    forward  teacher-forced passes over [batch, seq_len] corpus chunks through the backbone
             (throughput-bound; the shape of a training step's forward)

Each rank keeps num_experts / ep_size experts per MoE layer and a full copy of everything else.
Ranks run different data but must call forward the same number of times, since the expert
dispatch/combine all-to-all is collective: every length here is therefore fixed.

Timing is done without the profiler; the profile is a separate, short pass. Every rank writes
result_rank{r}.json (+ trace/ops/routing files) into --out-dir/<workload tag>; scripts/summarize_run.py
aggregates them and merges the traces.

Launch with scripts/slurm/launch.sh (srun, one task per GPU, any number of nodes).
"""

import argparse
import json
import os
import statistics
import time

import deepspeed.comm as dist
import numpy as np
import torch

from specep.data import decode_batch, forward_batches, read_jsonl, shard
from specep.model import load_ep_config, load_ep_model, load_tokenizer
from specep.profiling import op_tables, profiled, stage_table
from specep.routing_trace import RoutingRecorder
from specep.runtime import init_distributed, rank_label
from specep.spec_layer import (extract_expert_weights, install_speculative_cache, install_static_cache,
                               static_cache_plan)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--ep-config", required=True, help="DeepSpeed config with an expert_parallel section")
    parser.add_argument("--ep-size", type=int, help="override autoep_size from the config; "
                        "0 runs the stock HF model without AutoEP (single-GPU baseline)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--tag-suffix", default="", help="appended to each workload's result directory name")
    parser.add_argument("--workloads", nargs="+", default=["decode:1"], metavar="MODE:BATCH",
                        help="workloads run back to back on one model load, e.g. decode:1 forward:16 "
                        "(BATCH is sequences per rank)")
    parser.add_argument("--new-tokens", type=int, default=128, help="decode: tokens generated per sequence")
    parser.add_argument("--seq-len", type=int, default=512, help="forward: tokens per sequence")
    parser.add_argument("--num-batches", type=int, default=4, help="forward: distinct batches per rank")
    parser.add_argument("--sharding", choices=["iid", "domain"], default="iid")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile-steps", type=int, default=8,
                        help="decode: tokens, forward: batches in the profiled pass (0 disables it)")
    parser.add_argument("--record-routing", action="store_true", help="save true and predicted expert ids")
    parser.add_argument("--save-hidden-layers", type=int, nargs="*", default=[],
                        help="with --record-routing: also save pre-attention activations of these layers")
    parser.add_argument("--cache-slots", type=int, default=0,
                        help="prototype: replicate this many remote experts per layer on every rank")
    parser.add_argument("--cache-policy", choices=["static", "speculative"], default="static",
                        help="static: fixed popular experts; speculative: refill every step from a host pool, "
                        "guided by the next layer's router applied one layer early")
    parser.add_argument("--cache-pool", type=int, default=96,
                        help="speculative: experts per layer kept in pinned host memory (most popular first)")
    parser.add_argument("--cache-margin", type=float, default=1.5,
                        help="speculative: predicted use must exceed a cached expert's by this factor to evict it")
    parser.add_argument("--cache-min-gain", type=float, default=0.0,
                        help="speculative: ... and by at least this many assignments (the break-even of copying "
                        "an expert against sending tokens; about 70 for inter-node NCCL on Perlmutter)")
    parser.add_argument("--cache-decay", type=float, default=0.0,
                        help="speculative: moving-average factor of predicted use (0 = this step only)")
    parser.add_argument("--cache-popularity", help="[L, E] .npy of expert usage that decides which experts are "
                        "replicated (default: arbitrary experts, for smoke tests)")
    parser.add_argument("--tiny-layers", type=int, help="smoke test: random model with this many layers")
    return parser.parse_args()


def timed(fn) -> float:
    """Wall time of ``fn`` with all ranks started together and the GPU drained before and after."""
    dist.barrier()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def reset_expert_counts(ep_layers):
    for layer in ep_layers:
        layer.tokens_per_expert.zero_()
        if hasattr(layer, "served"):
            layer.served.zero_()
        if hasattr(layer, "swaps"):
            layer.swaps.zero_()


@torch.inference_mode()
def verify_cache(model, ep_layers, input_ids, rank):
    """The expert cache must not change the model's output: compare one forward with it off and on."""
    outputs = []
    for enabled in (False, True):
        for layer in ep_layers:
            layer.cache_enabled = enabled
        dist.barrier()
        outputs.append(model.model(input_ids=input_ids, use_cache=False).last_hidden_state.float())
    error = (outputs[0] - outputs[1]).abs().max().item()
    scale = outputs[0].abs().mean().item()
    print(f"[rank {rank}] cache check: max |diff| {error:.4f} against mean |activation| {scale:.4f}", flush=True)
    return error / scale


def expert_counts(ep_layers):
    """[L, E] assignments this rank routed to each global expert since the last reset."""
    if not ep_layers:
        return torch.zeros(0, 0)
    return torch.stack([layer.tokens_per_expert for layer in ep_layers]).cpu()


def run_workload(args, mode, batch_size, rank, world_size, ep_size, tokenizer, model, ep_layers, recorder):
    cache = f"_c{args.cache_slots}{args.cache_policy[:4]}" if args.cache_slots else ""
    tag = f"{mode}_ep{ep_size}_w{world_size}_b{batch_size}{cache}{args.tag_suffix}"
    out_dir = os.path.join(args.out_dir, tag)
    os.makedirs(out_dir, exist_ok=True)

    # `step(n)` does n units of work, a unit being one token (decode) or one batch (forward).
    if mode == "decode":
        prompts = shard(read_jsonl(os.path.join(args.data_dir, "prompts.jsonl")), rank, world_size, "iid")
        inputs = decode_batch(tokenizer, prompts, batch_size).to("cuda")
        domains = ["instruct"] * batch_size

        def step(n):
            # min == max so that every rank runs exactly n decoding steps.
            return model.generate(**inputs, min_new_tokens=n, max_new_tokens=n, do_sample=False,
                                  pad_token_id=tokenizer.pad_token_id)

        warmup_units, timed_units = 4, args.new_tokens
        tokens_per_unit = batch_size
    else:
        corpus = shard(read_jsonl(os.path.join(args.data_dir, "corpus.jsonl")), rank, world_size, args.sharding)
        batches = list(forward_batches(tokenizer, corpus, batch_size, args.seq_len, args.num_batches))
        domains = [d for _, batch_domains in batches for d in batch_domains]

        def step(n):
            # The backbone only: the LM head adds a [B, S, vocab] matmul that is irrelevant to EP.
            for ids, _ in batches[:n]:
                model.model(input_ids=ids.cuda(), use_cache=False)

        warmup_units, timed_units = 1, args.num_batches
        tokens_per_unit = batch_size * args.seq_len

    result = {
        "tag": tag, "rank": rank, "label": rank_label(rank), "world_size": world_size, "ep_size": ep_size,
        "mode": mode, "batch_size": batch_size, "sharding": args.sharding,
        "units": timed_units, "tokens_per_unit": tokens_per_unit, "cache_slots": args.cache_slots,
        "cache_policy": args.cache_policy if args.cache_slots else None,
    }  # yapf: disable
    if args.cache_slots:
        check_ids = inputs["input_ids"] if mode == "decode" else batches[0][0].cuda()
        result["cache_relative_error"] = verify_cache(model, ep_layers, check_ids, rank)

    with torch.inference_mode():
        dist.barrier()
        step(warmup_units)  # triton/cudnn/NCCL init

        # ---- timing, profiler off ----
        reset_expert_counts(ep_layers)
        first_unit_s, total_s = [], []
        for _ in range(args.repeats):
            if mode == "decode":
                first_unit_s.append(timed(lambda: step(1)))  # prefill + first token
            total_s.append(timed(lambda: step(timed_units)))
        result["total_s"] = total_s
        if mode == "decode":
            # Steady-state decoding speed, with the prompt prefill subtracted out.
            result["first_unit_s"] = first_unit_s
            rates = [tokens_per_unit * (timed_units - 1) / (t - f) for t, f in zip(total_s, first_unit_s)]
        else:
            rates = [tokens_per_unit * timed_units / t for t in total_s]
        result["tokens_per_s"] = statistics.median(rates)
        result["tokens_per_s_all"] = rates
        result["expert_counts"] = expert_counts(ep_layers).tolist()
        if args.cache_slots:
            # Assignments this rank served from [its cache, its home experts, other ranks].
            result["served"] = torch.stack([layer.served for layer in ep_layers]).sum(dim=0).tolist()
        if args.cache_slots and args.cache_policy == "speculative":
            # Experts copied host -> GPU, per layer per forward call (timed section only).
            calls = args.repeats * (timed_units if mode == "forward" else timed_units + 1)
            result["swaps_per_layer_call"] = sum(int(layer.swaps) for layer in ep_layers) / len(ep_layers) / calls
        result["gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"[rank {rank}] {tag}: {result['tokens_per_s']:.1f} tok/s per rank "
              f"(repeats: {', '.join(f'{r:.1f}' for r in rates)})", flush=True)

        # ---- profile, short ----
        if args.profile_steps:
            with profiled(mode) as prof:
                step(min(args.profile_steps, timed_units))
            result["profile_units"] = min(args.profile_steps, timed_units)
            result["stages"] = stage_table(prof, mode)
            with open(os.path.join(out_dir, f"ops_rank{rank}.txt"), "w") as f:
                f.write(op_tables(prof))
            prof.export_chrome_trace(os.path.join(out_dir, f"trace_rank{rank}.json.gz"))

        # ---- routing trace ----
        if recorder is not None:
            dist.barrier()
            recorder.reset()
            recorder.enabled = True
            step(timed_units)
            recorder.enabled = False
            recorder.save(os.path.join(out_dir, f"routing_rank{rank}.npz"), domains=domains, mode=mode)

    with open(os.path.join(out_dir, f"result_rank{rank}.json"), "w") as f:
        json.dump(result, f)
    dist.barrier()


def main():
    args = parse_args()
    rank, world_size = init_distributed()
    ep_config = load_ep_config(args.ep_config, args.ep_size) if args.ep_size != 0 else None
    ep_size = ep_config.autoep_size if ep_config else 0

    tokenizer = load_tokenizer(args.model_path)
    cache = {}

    def stash_cache_weights(hf_model, specs):
        popularity = np.ones((len(specs), specs[0].num_experts))
        if args.cache_popularity:
            popularity = np.load(args.cache_popularity)
        speculative = args.cache_policy == "speculative"
        cache["plan"] = static_cache_plan(popularity, ep_size, rank % ep_size,
                                          args.cache_pool if speculative else args.cache_slots)
        cache["weights"] = extract_expert_weights(hf_model, specs, cache["plan"], pinned_host=speculative)

    model, ep_layers = load_ep_model(args.model_path, ep_config, rank, world_size, tiny_layers=args.tiny_layers,
                                     before_replace=stash_cache_weights if args.cache_slots else None)
    if args.cache_slots and args.cache_policy == "speculative":
        install_speculative_cache(ep_layers, cache["plan"], cache["weights"], args.cache_slots, args.cache_margin,
                                  args.cache_decay, args.cache_min_gain)
    elif args.cache_slots:
        install_static_cache(ep_layers, cache["plan"], cache["weights"])
    cache.clear()
    # NCCL allocates outside PyTorch's pool; give back what building the caches left reserved.
    torch.cuda.empty_cache()
    recorder = None
    if args.record_routing:
        recorder = RoutingRecorder(model.model.layers, ep_layers, hidden_layers=args.save_hidden_layers)

    for workload in args.workloads:
        mode, batch_size = workload.split(":")
        run_workload(args, mode, int(batch_size), rank, world_size, ep_size, tokenizer, model,
                     ep_layers, recorder)


if __name__ == "__main__":
    main()
