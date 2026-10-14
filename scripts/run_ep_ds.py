"""
DeepSpeed AutoEP (expert parallelism) inference + PyTorch profiler for Qwen3.6-35B-A3B (text only).

Each rank keeps num_experts / ep_size experts per MoE layer and a full copy of everything else.
Ranks run different prompts (data parallel) but must call forward the same number of times,
since the expert dispatch/combine all-to-all is collective: generation length is therefore fixed.

Launch with scripts/run_ep_ds.sh (torchrun, one process per GPU).

Notes:
    AutoEP is applied directly rather than through deepspeed.initialize(), which would build a
    training engine (optimizer, fp32 master weights) that inference doesn't need.
"""

import argparse
import os
import time

import hjson
import torch
import deepspeed
import deepspeed.comm as dist
from deepspeed.module_inject.auto_ep import AutoEP
from deepspeed.module_inject.auto_ep_config import parse_autoep_config, validate_autoep_config
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "Explain expert parallelism in one short paragraph.",
    "Write a haiku about supercomputers.",
    "What is the difference between a mixture-of-experts layer and a dense MLP?",
    "Summarize how all-to-all communication works in MPI.",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--deepspeed", required=True, help="DeepSpeed config with an expert_parallel section")
    parser.add_argument("--out-dir", default="profiles")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()

    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))

    ep_config = parse_autoep_config(hjson.load(open(args.deepspeed))["expert_parallel"])
    validate_autoep_config(ep_config, world_size, pp_size=1, tp_size=1, sp_size=1)

    # AutoModelForCausalLM loads only the text backbone (model_type qwen3_5_moe_text), which is
    # what the AutoEP preset expects. Weights are loaded on CPU so that only local experts hit the GPU.
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model, info = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"][:5]

    auto_ep = AutoEP(model, ep_config)
    specs = auto_ep.ep_parser()
    auto_ep.replace_moe_layers(specs, ep_size=ep_config.autoep_size, ep_rank=rank % ep_config.autoep_size)
    for module in model.modules():
        if getattr(module, "_is_autoep_layer", False):
            module.set_deepspeed_parallelism()
    model = model.cuda().eval()
    torch.cuda.synchronize()
    print(f"[rank {rank}] {len(specs)} MoE layers -> AutoEP, "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.1f}B local params, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU, setup {time.time() - t0:.0f}s", flush=True)

    messages = [{"role": "user", "content": PROMPTS[rank % len(PROMPTS)]}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to("cuda")

    def generate(n):
        # min == max so that every rank runs exactly n decoding steps.
        return model.generate(**inputs, min_new_tokens=n, max_new_tokens=n, do_sample=False)

    with torch.inference_mode():
        dist.barrier()
        generate(4)  # warmup (triton/cudnn/NCCL init)

        dist.barrier()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.time()
            with record_function("generate"):
                outputs = generate(args.max_new_tokens)
                torch.cuda.synchronize()
            elapsed = time.time() - t0

    text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    print(f"[rank {rank}] {args.max_new_tokens} tokens in {elapsed:.2f}s "
          f"({args.max_new_tokens / elapsed:.1f} tok/s, profiler on)\n{text}\n", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    events = prof.key_averages()
    with open(f"{args.out_dir}/summary_rank{rank}.txt", "w") as f:
        f.write(f"prompt: {messages[0]['content']}\noutput: {text}\n"
                f"{args.max_new_tokens} new tokens, {elapsed:.2f}s wall, ep_size={ep_config.autoep_size}\n\n")
        f.write("== AutoEP stages (summed over layers and decoding steps) ==\n")
        f.write(f"{'name':24s}{'calls':>8s}{'cpu_total_ms':>14s}{'cuda_kernel_ms':>15s}\n")
        for e in sorted(events, key=lambda e: e.key):
            # CPU-side ranges only: cpu = wall time inside the range, cuda = kernels launched from it.
            if (e.key == "generate" or e.key.startswith("autoep/")) and e.device_type == DeviceType.CPU:
                f.write(f"{e.key:24s}{e.count:8d}{e.cpu_time_total / 1e3:14.1f}{e.device_time_total / 1e3:15.1f}\n")
        f.write("\n== top ops by CUDA time ==\n" + events.table(sort_by="cuda_time_total", row_limit=40))
        f.write("\n\n== top ops by self CPU time ==\n" + events.table(sort_by="self_cpu_time_total", row_limit=40))
    if rank == 0:
        prof.export_chrome_trace(f"{args.out_dir}/trace_rank0.json.gz")  # open in chrome://tracing or perfetto

    dist.barrier()


if __name__ == "__main__":
    main()
