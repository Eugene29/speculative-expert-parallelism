"""DeepEP v1 token exchange for AutoEP layers (--ep-backend deepep_v1).

AutoEP's built-in comm_backend="deepep" targets DeepEP v2 (ElasticBuffer), which needs
Hopper. Perlmutter has A100s, so this uses the v1 Buffer (tag v1.2.1, built with
DISABLE_SM90_FEATURES=1): normal-mode intranode kernels over NVLink, no FP8, no
low-latency mode, single node only.

v1 dispatch sends each token once per destination rank instead of once per selected
expert; the receiver expands it to the local experts it chose, and combine sums the
per-rank partial outputs back on the source rank.

Env knobs:
    DEEPEP_NUM_SMS  SMs DeepEP's kernels may occupy (default 20, DeepEP's own default).
"""

import os

import torch
import deep_ep
from torch.profiler import record_function
from deepspeed.module_inject.auto_ep_layer import permute_by_local_expert, unpermute_by_local_expert

from utils import print0

NUM_SMS = int(os.environ.get("DEEPEP_NUM_SMS", 20))

# One buffer serves every layer: layers run one after another, and each buffer pins
# NVLink memory on every rank.
_buffer = None


def _run_local_experts(layer, recv_x, recv_topk_idx, recv_topk_weights, counts_per_expert):
    """Per received token, the weighted sum of the local experts it chose. -> [R, H] bf16"""
    # recv_topk_idx holds local expert ids, or -1 for experts on other ranks. Expand to one
    # row per (token, local expert), grouped by expert, as the grouped GEMM expects.
    token_ids, slots = (recv_topk_idx >= 0).nonzero(as_tuple=True)
    expert_ids = recv_topk_idx[token_ids, slots]
    order = torch.argsort(expert_ids, stable=True)
    token_ids = token_ids[order]
    slots = slots[order]

    rows = recv_x[token_ids]
    weights = recv_topk_weights[token_ids, slots].unsqueeze(1)
    if layer.score_apply == "pre":
        rows = (rows.float() * weights).to(rows.dtype)

    counts = torch.tensor(counts_per_expert, dtype=torch.int32, device=recv_x.device)
    permuted, perm_indices, aligned_counts, n_rows = permute_by_local_expert(rows, counts)
    expert_out = layer.experts(permuted, aligned_counts)
    expert_out = unpermute_by_local_expert(expert_out, perm_indices, n_rows).float()
    if layer.score_apply == "post":
        expert_out = expert_out * weights

    # Reduce in fp32 like AutoEP's combine; DeepEP's combine takes bf16.
    partial = torch.zeros(recv_x.shape, dtype=torch.float32, device=recv_x.device)
    partial.index_add_(0, token_ids, expert_out)
    return partial.to(recv_x.dtype)


# DeepEP returns Python lists and handles and syncs with the CPU, so keep it out of the graph.
@torch._dynamo.disable
def route(layer, x, ro):
    if x.dtype != torch.bfloat16:
        raise TypeError(f"DeepEP v1 dispatches bfloat16 only, got {x.dtype}")
    topk_idx = ro.selected_experts.to(torch.int64)
    topk_weights = ro.top_scores.float()

    with record_function("autoep/split_plan"):
        num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = _buffer.get_dispatch_layout(
            topk_idx, layer.num_experts)

    with record_function("autoep/dispatch_a2a"):
        recv_x, recv_topk_idx, recv_topk_weights, counts_per_expert, handle, _ = _buffer.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
        )

    with record_function("autoep/experts"):
        partial = _run_local_experts(layer, recv_x, recv_topk_idx, recv_topk_weights, counts_per_expert)

    with record_function("autoep/combine_a2a"):
        combined, _, _ = _buffer.combine(partial, handle)
    return combined


def make_route(layers):
    global _buffer
    layer = layers[0]
    group = layer.ep_group
    group_size = group.size()

    # Buffer construction exchanges IPC handles over the group, so its NCCL communicator
    # must exist first; a barrier forces the lazy init.
    torch.distributed.barrier(group=group, device_ids=[torch.cuda.current_device()])

    deep_ep.Buffer.set_num_sms(NUM_SMS)
    hidden_bytes = layer.hidden_size * torch.finfo(torch.bfloat16).bits // 8
    configs = (deep_ep.Buffer.get_dispatch_config(group_size), deep_ep.Buffer.get_combine_config(group_size))
    num_nvl_bytes = max(c.get_nvl_buffer_size_hint(hidden_bytes, group_size) for c in configs)
    _buffer = deep_ep.Buffer(group, num_nvl_bytes, 0)
    print0(f"DeepEP v1: {group_size} ranks, {NUM_SMS} SMs, {num_nvl_bytes / 2**20:.0f} MiB NVLink buffer")
    return route
