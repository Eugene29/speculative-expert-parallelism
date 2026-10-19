"""Tutel token exchange for AutoEP layers (--ep-backend tutel).

Follows tutel.impls.moe_layer.MOELayer.forward: extract_critical -> fast_encode into a
dense [E, capacity, H] buffer -> all_to_all -> experts -> all_to_all -> fast_decode.
Every expert is padded to the same capacity, so the all-to-all has equal splits and needs
no split-size exchange, at the cost of moving and computing padding rows.

Env knobs:
    TUTEL_CAPACITY_FACTOR  0 (default) sizes capacity to the busiest expert across the EP
                           group, so no token is dropped and outputs match AutoEP. > 0 uses
                           Tutel's fixed capacity and drops overflow tokens.
    TUTEL_OVERLAP_DEGREE   1 (default) runs a2a and experts back to back. > 1 uses Tutel's
                           a2a_ffn_overlap_forward to pipeline them in that many chunks.
"""

import os

import torch
from torch.profiler import record_function
from tutel.impls import communicate as C
from tutel.impls.fast_dispatch import extract_critical, fast_decode, fast_encode
from tutel.impls.overlap import a2a_ffn_overlap_forward
from deepspeed.moe.ep_kernels import TOKEN_GROUP_ALIGN_SIZE_M

from utils import print0

CAPACITY_FACTOR = float(os.environ.get("TUTEL_CAPACITY_FACTOR", 0))
OVERLAP_DEGREE = int(os.environ.get("TUTEL_OVERLAP_DEGREE", 1))


# Built outside the graph: Inductor's pointless_cumsum_replacement pass crashes on the
# grouped GEMM's cumsum over a full() with a symbolic fill (int() ... not 'Node', torch 2.14).
@torch._dynamo.disable
def _uniform_counts(num_local_experts, rows, device):
    return torch.full((num_local_experts, ), rows, dtype=torch.int32, device=device)


def _run_experts(layer, expert_input):
    """[E_local, rows, H] -> [E_local, rows, H]; every expert gets the same padded row count."""
    num_local_experts, rows, hdim = expert_input.shape
    counts = _uniform_counts(num_local_experts, rows, expert_input.device)
    out = layer.experts(expert_input.reshape(-1, hdim), counts)
    return out.view(num_local_experts, rows, hdim)


# Compiled, this route ran 2.6-3.3 s/forward vs 1.9 s eager and peaked at 36.5 of 40 GB:
# capacity changes every layer and batch, so the padded buffers keep re-specializing.
@torch._dynamo.disable
def route(layer, x, ro):
    num_tokens = x.shape[0]
    is_postscore = layer.score_apply == "post"

    with record_function("autoep/split_plan"):
        # extract_critical runs its own top-k over a dense score matrix. Scattering the
        # router's already-normalized scores makes it pick the same experts and gates.
        scores = torch.zeros(num_tokens, layer.num_experts, dtype=torch.float32, device=x.device)
        scores.scatter_(1, ro.selected_experts.long(), ro.top_scores.float())
        # Capacity must be a multiple of the GEMM alignment, per overlap chunk.
        crit, _ = extract_critical(scores,
                                   top_k=layer.top_k,
                                   loss_fn=None,
                                   capacity_factor=CAPACITY_FACTOR,
                                   normalize_gate=False,
                                   alignment=TOKEN_GROUP_ALIGN_SIZE_M * OVERLAP_DEGREE,
                                   group=layer.ep_group)

    # Tutel encodes and decodes in the routing dtype (fp32) and communicates in x's dtype.
    with record_function("autoep/dispatch_a2a"):
        y = fast_encode(x.float(), crit, is_postscore).to(x.dtype)  # [E, C, H]

    if OVERLAP_DEGREE > 1:
        with record_function("autoep/experts"):
            y = a2a_ffn_overlap_forward(y,
                                        expert_fn=lambda t: _run_experts(layer, t),
                                        a2a_ffn_overlap_degree=OVERLAP_DEGREE,
                                        use_2dh=False,
                                        group=layer.ep_group)
    else:
        with record_function("autoep/dispatch_a2a"):
            y = C.all_to_all(y, 1, 0, group=layer.ep_group)  # [E_local, W * C, H]
        with record_function("autoep/experts"):
            y = _run_experts(layer, y)
        with record_function("autoep/combine_a2a"):
            y = C.all_to_all(y, 0, 1, group=layer.ep_group)  # [E, C, H]

    with record_function("autoep/combine_a2a"):
        return fast_decode(y.float(), crit, is_postscore).to(x.dtype)  # [T, H]


def make_route(layers):
    print0(f"Tutel: capacity_factor={CAPACITY_FACTOR} overlap_degree={OVERLAP_DEGREE}")
    return route
