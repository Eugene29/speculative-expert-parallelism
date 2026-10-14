"""Load the Qwen3.6 text backbone and shard its MoE layers with DeepSpeed AutoEP."""

import resource
import time

import hjson
import torch
from deepspeed.module_inject.auto_ep import AutoEP
from deepspeed.module_inject.auto_ep_config import parse_autoep_config, validate_autoep_config
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_ep_config(path: str, ep_size: int | None = None):
    """Parse the expert_parallel section of a DeepSpeed config, optionally overriding the EP size."""
    section = dict(hjson.load(open(path))["expert_parallel"])
    if ep_size is not None:
        section["autoep_size"] = ep_size
    return parse_autoep_config(section)


def load_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"  # batched generation continues from the last position
    return tokenizer


def _build_hf_model(model_path: str, tiny_layers: int | None):
    """Return the HF text backbone on CPU: real weights, or a truncated random model for smoke tests."""
    if tiny_layers is None:
        # AutoModelForCausalLM loads only the text backbone (model_type qwen3_5_moe_text), which is
        # what the AutoEP preset expects. Weights stay on CPU so that only local experts hit the GPU.
        model, info = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, output_loading_info=True)
        assert not info["missing_keys"], info["missing_keys"][:5]
        return model

    config = AutoConfig.from_pretrained(model_path).text_config
    config.num_hidden_layers = tiny_layers
    # Generation needs at least one full-attention layer for its cache bookkeeping.
    config.layer_types = (["linear_attention", "full_attention"] * tiny_layers)[:tiny_layers]
    torch.manual_seed(0)  # every rank must build identical routers and experts
    return AutoModelForCausalLM.from_config(config).to(torch.bfloat16)


def load_ep_model(model_path: str, ep_config, rank: int, world_size: int, tiny_layers: int | None = None,
                  before_replace=None):
    """Build the model with its MoE blocks replaced by AutoEP layers and move it to the current GPU.

    With ``ep_config=None`` the unmodified HF model is returned instead (needs a GPU that fits it).

    ``before_replace(model, specs)`` runs while the full, unsharded expert weights are still
    reachable on CPU; the speculative prototype uses it to keep a handle on them.

    Returns ``(model, ep_layers)`` with ``ep_layers`` in depth order.
    """
    t0 = time.time()
    model = _build_hf_model(model_path, tiny_layers)
    if ep_config is None:
        # Stock HF model on one GPU, as the baseline for AutoEP's own expert implementation.
        return model.cuda().eval(), []
    validate_autoep_config(ep_config, world_size, pp_size=1, tp_size=1, sp_size=1)

    # AutoEP is applied directly rather than through deepspeed.initialize(), which would build a
    # training engine (optimizer, fp32 master weights) that inference doesn't need.
    auto_ep = AutoEP(model, ep_config)
    specs = auto_ep.ep_parser()
    if before_replace is not None:
        before_replace(model, specs)
    auto_ep.replace_moe_layers(specs, ep_size=ep_config.autoep_size, ep_rank=rank % ep_config.autoep_size)
    ep_layers = [m for m in model.modules() if getattr(m, "_is_autoep_layer", False)]
    for layer in ep_layers:
        layer.set_deepspeed_parallelism()
    model = model.cuda().eval()
    torch.cuda.synchronize()
    print(f"[rank {rank}] {len(ep_layers)} MoE layers -> AutoEP(ep_size={ep_config.autoep_size}), "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.1f}B local params, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU, "
          f"host peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} GiB, "
          f"setup {time.time() - t0:.0f}s", flush=True)
    return model, ep_layers
