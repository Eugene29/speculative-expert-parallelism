"""Prototype: an AutoEP MoE layer that also holds copies of some of the other ranks' experts.

Each rank keeps its ``E / ep_size`` home experts, as in AutoEP, plus ``slots`` cache slots filled
with replicas of remote experts. An assignment whose expert is cached is computed on the token's
own rank; only the remainder goes through the dispatch/combine all-to-all. Because the replicas are
exact copies, the layer's output is unchanged (up to bf16 summation order).

Two policies decide what is cached:

    static       a fixed set of popular experts, loaded once (``install_static_cache``).
    speculative  before layer L runs, its router is applied to the previous layer's MoE input to
                 predict which experts this rank's tokens will need; predicted experts that are
                 not cached are copied in from a pinned host pool on a side CUDA stream, so the
                 copy overlaps with the rest of layer L-1 and the attention of layer L
                 (``install_speculative_cache``).

DeepSpeed is not modified: existing AutoEPMoELayer instances are converted in place.
"""

import deepspeed.comm as dist
import numpy as np
import torch
from deepspeed.moe.ep_count import count_tokens_per_expert
from deepspeed.moe.ep_experts import GroupedExperts
from deepspeed.moe.ep_repack import repack_expert_weights
from deepspeed.module_inject.auto_ep_layer import (AutoEPMoELayer, RouterOutput, _AllToAllV,
                                                   apply_scores_before_experts_if_enabled, combine_from_routed,
                                                   fused_token_ops, permute_by_local_expert,
                                                   unpermute_by_local_expert)
from torch.profiler import record_function


def static_cache_plan(popularity: np.ndarray, ep_size: int, ep_rank: int, slots: int) -> np.ndarray:
    """The ``slots`` most popular experts that are not home on ``ep_rank``: ``[L, E]`` -> ``[L, slots]``."""
    num_experts = popularity.shape[1]
    per_rank = num_experts // ep_size
    scores = popularity.astype(np.float64).copy()
    scores[:, ep_rank * per_rank:(ep_rank + 1) * per_rank] = -1  # home experts need no copy
    return np.argsort(-scores, axis=1, kind="stable")[:, :slots]


def extract_expert_weights(model, specs, plan: np.ndarray, pinned_host: bool = False):
    """Copy the planned experts of every MoE layer out of the unsharded HF model, in GroupedExperts layout.

    Must run before AutoEP replaces the layers, while every expert is still present on this rank.
    By default the copies go straight to the GPU so that host memory does not grow; with
    ``pinned_host`` they stay in page-locked host memory, as the pool speculative fills read from.
    Returns ``[(w1, w2, w3)]`` per layer, each ``[len(plan[layer]), ...]``.
    """
    weights = []
    for spec, expert_ids in zip(specs, plan):
        source = getattr(model.get_submodule(spec.moe_module_name), spec.experts_name)
        # ep_size = num_experts makes "rank e" own exactly expert e.
        parts = [repack_expert_weights(source, spec, ep_rank=int(e), ep_size=spec.num_experts) for e in expert_ids]
        stacked = (torch.cat([p[i] for p in parts]) for i in range(3))
        weights.append(tuple(w.pin_memory() if pinned_host else w.cuda() for w in stacked))
    return weights


class SpecEPMoELayer(AutoEPMoELayer):
    """AutoEPMoELayer plus a cache of replicated remote experts.

    ``self.experts`` holds the home experts followed by the cache slots, so that tokens arriving
    from other ranks and tokens served from the cache run through one grouped GEMM.
    """

    @classmethod
    def convert(cls, layer: AutoEPMoELayer, slots: int) -> "SpecEPMoELayer":
        """Turn an AutoEP layer that is already on its GPU into a SpecEP layer with an empty cache."""
        if layer.ep_size == 1 or layer.folding_group_handles is not None:
            raise ValueError("the expert cache needs plain expert parallelism with ep_size > 1")
        home = layer.experts
        device, dtype = home.w1.device, home.w1.dtype
        experts = GroupedExperts(dim=layer.hidden_size, hidden_dim=home.w1.shape[1],
                                 num_experts=layer.num_local_experts + slots, use_grouped_mm=home.use_grouped_mm)
        experts.use_triton_grouped_mm = home.use_triton_grouped_mm
        experts.to(device, dtype).requires_grad_(False)
        for name in ("w1", "w2", "w3"):
            getattr(experts, name).data[:layer.num_local_experts] = getattr(home, name).data
        layer.experts = experts

        layer.__class__ = cls
        layer.cache_slots = slots
        # slot_of[e] is the cache slot holding global expert e, or -1.
        layer.register_buffer("slot_of", torch.full((layer.num_experts, ), -1, dtype=torch.long, device=device),
                              persistent=False)
        # Assignments this rank served from [cache, home experts, other ranks].
        layer.register_buffer("served", torch.zeros(3, dtype=torch.long, device=device), persistent=False)
        layer.cache_enabled = True
        layer.__dict__["next_layer"] = None  # not a submodule: set by install_speculative_cache
        layer.pool = None
        layer._fill_pending = False
        return layer

    def _cache_weights(self):
        """Views of the cache slots inside the expert weight tensors."""
        return tuple(w[self.num_local_experts:] for w in (self.experts.w1, self.experts.w2, self.experts.w3))

    @torch.no_grad()
    def fill(self, slots: torch.Tensor, expert_ids: torch.Tensor, w1, w2, w3) -> None:
        """Load experts ``expert_ids`` into cache ``slots``, evicting whatever those slots held."""
        self.slot_of[self.slot_of.unsqueeze(1).eq(slots).any(dim=1)] = -1
        for cached, new in zip(self._cache_weights(), (w1, w2, w3)):
            cached[slots] = new
        self.slot_of[expert_ids] = slots

    def attach_pool(self, pool_ids: torch.Tensor, pool_weights, side_stream, margin: float, decay: float,
                    min_gain: float = 0.0) -> None:
        """Enable speculative fills from a pinned host pool holding experts ``pool_ids``.

        ``margin``: a predicted expert replaces a cached one only if its score is more than
        ``margin`` times higher, which keeps near-ties from churning the cache.
        ``min_gain``: ... and only if it is predicted to serve at least this many more assignments.
        Copying an expert costs far more bytes than sending a token, so a swap pays for itself
        only above ``expert_bytes / host_bandwidth * network_bandwidth / (2 * token_bytes)``.
        ``decay``: scores are an exponential moving average of predicted use; 0 trusts only the
        current step (large batches), values near 1 behave like a frequency/recency cache (decode).
        """
        device = self.slot_of.device
        self.pool = pool_weights
        self.side_stream = side_stream
        self.margin, self.decay, self.min_gain = margin, decay, min_gain
        pool_ids = pool_ids.to(device)
        self.register_buffer("pool_index", torch.full((self.num_experts, ), -1, dtype=torch.long, device=device),
                             persistent=False)
        self.pool_index[pool_ids] = torch.arange(len(pool_ids), device=device)
        self.register_buffer("score", torch.zeros(self.num_experts, device=device), persistent=False)
        self.register_buffer("expert_in_slot", pool_ids[:self.cache_slots].clone(), persistent=False)
        self.register_buffer("swaps", torch.zeros((), dtype=torch.long, device=device), persistent=False)
        slots = torch.arange(self.cache_slots, device=device)
        self.fill(slots, self.expert_in_slot, *(w[:self.cache_slots].to(device) for w in pool_weights))

    @torch.no_grad()
    def speculate(self, previous_moe_input: torch.Tensor) -> None:
        """Predict this layer's routing from the previous layer's MoE input and start fetching experts."""
        with record_function("specep/speculate"):
            predicted = self.router.gate(previous_moe_input).topk(self.top_k, dim=-1).indices
            counts = count_tokens_per_expert(predicted, self.num_experts)
            self.score.mul_(self.decay).add_(counts)

            # Pair the best uncached pool experts with the weakest cached ones and swap while it pays.
            candidates = self.score.masked_fill(self.pool_index < 0, -1.0)
            candidates[self.expert_in_slot] = -1.0
            best_scores, best_experts = candidates.topk(self.cache_slots)
            weakest_scores, weakest_slots = self.score[self.expert_in_slot].sort()
            swap = (best_scores > self.margin * weakest_scores) & (best_scores - weakest_scores > self.min_gain)
            # One host sync; it also guarantees earlier readers of this cache have finished.
            slots, pool_rows = torch.stack((weakest_slots, self.pool_index[best_experts]))[:, swap].tolist()
            if not slots:
                return
            with torch.cuda.stream(self.side_stream):
                for slot, row in zip(slots, pool_rows):
                    for cached, pooled in zip(self._cache_weights(), self.pool):
                        cached[slot].copy_(pooled[row], non_blocking=True)
            self._fill_pending = True

            slots, experts = weakest_slots[swap], best_experts[swap]
            self.slot_of[self.expert_in_slot[slots]] = -1
            self.slot_of[experts] = slots
            self.expert_in_slot[slots] = experts
            self.swaps += len(slots)

    def forward(self, hidden_states: torch.Tensor):
        bsz, seqlen, hdim = hidden_states.shape
        ep_size, num_home, num_slots = self.ep_size, self.num_local_experts, self.cache_slots
        x = hidden_states.reshape(-1, hdim)  # [T, H]
        with record_function("autoep/router"):
            ro = RouterOutput(*self.router(x, self.expert_bias))
        with torch.no_grad():
            self.tokens_per_expert.add_(ro.num_tokens_per_expert)
        if self.cache_enabled and self.next_layer is not None:
            self.next_layer.speculate(x)
        if self._fill_pending:
            # Experts fetched for this layer must have landed before the cache is read.
            torch.cuda.current_stream().wait_stream(self.side_stream)
            self._fill_pending = False

        # Order the T*K assignments as [cached, by slot | everything else, by global expert id].
        with record_function("specep/partition"):
            experts = ro.selected_experts.reshape(-1)
            slots = self.slot_of[experts] if self.cache_enabled else torch.full_like(experts, -1)
            key = torch.where(slots >= 0, slots, num_slots + experts)
            order = torch.argsort(key, stable=True)
            counts = count_tokens_per_expert(key, num_slots + self.num_experts)  # unlike bincount, no host sync
            cache_counts, routed_counts = counts[:num_slots], counts[num_slots:]

        # As AutoEP's split plan: exchange per-expert counts, then read all sizes in one host sync.
        with record_function("autoep/split_plan"):
            send_counts = routed_counts.view(ep_size, num_home)  # row = destination rank
            recv_counts = torch.empty_like(send_counts)  # row = source rank
            dist.all_to_all_single(recv_counts.view(-1), send_counts.reshape(-1).contiguous(), group=self.ep_group)
            sizes = torch.cat((send_counts.sum(dim=1), recv_counts.sum(dim=1), cache_counts.sum().view(1)))
            sizes = sizes.cpu().tolist()
            input_splits, output_splits, num_cached = sizes[:ep_size], sizes[ep_size:2 * ep_size], sizes[-1]
        with torch.no_grad():
            from_home = send_counts[self.ep_rank].sum()
            self.served += torch.stack((cache_counts.sum(), from_home, routed_counts.sum() - from_home))

        cached_idx, routed_idx = order[:num_cached], order[num_cached:]
        flat_scores = ro.top_scores.reshape(-1)
        routed = apply_scores_before_experts_if_enabled(x[routed_idx // self.top_k], flat_scores[routed_idx],
                                                        score_apply=self.score_apply)
        cached = apply_scores_before_experts_if_enabled(x[cached_idx // self.top_k], flat_scores[cached_idx],
                                                        score_apply=self.score_apply)

        # Everything not cached takes the ordinary AutoEP route (home experts included).
        with record_function("autoep/dispatch_a2a"):
            received = _AllToAllV.apply(self.ep_group, routed, input_splits, output_splits)

        # Cached assignments never leave this rank: they join the received tokens as one more
        # "source" whose experts are the cache slots.
        with record_function("autoep/experts"):
            group_counts = recv_counts.new_zeros((ep_size + 1, num_home + num_slots))
            group_counts[:ep_size, :num_home] = recv_counts
            group_counts[ep_size, num_home:] = cache_counts
            tokens, perm, aligned_counts, n_tokens = permute_by_local_expert(torch.cat((received, cached)),
                                                                             group_counts)
            tokens = unpermute_by_local_expert(self.experts(tokens, aligned_counts), perm, n_tokens)
            received, cached = tokens[:received.shape[0]], tokens[received.shape[0]:]

        with record_function("autoep/combine_a2a"):
            routed = _AllToAllV.apply(self.ep_group, received, output_splits, input_splits)

        expert_output = torch.cat((cached, routed))  # rows follow `order`
        if self.combine_impl == "fused_weighted_sum":
            output = fused_token_ops.fused_weighted_restore(expert_output, top_scores=ro.top_scores,
                                                            token_indices_sorted=order, top_k=self.top_k,
                                                            shape=(bsz, seqlen, hdim))
        else:
            output = combine_from_routed(expert_output, top_scores=ro.top_scores, token_indices_sorted=order,
                                         top_k=self.top_k, score_apply=self.score_apply,
                                         combine_impl=self.combine_impl, shape=(bsz, seqlen, hdim))
        return self._finalize_output(output, x, hidden_states, hdim)


def install_static_cache(ep_layers, plan: np.ndarray, weights) -> list[SpecEPMoELayer]:
    """Convert every AutoEP layer and fill its cache with the planned experts."""
    converted = []
    for layer, expert_ids, (w1, w2, w3) in zip(ep_layers, plan, weights):
        layer = SpecEPMoELayer.convert(layer, slots=len(expert_ids))
        device = layer.slot_of.device
        layer.fill(torch.arange(len(expert_ids), device=device), torch.as_tensor(expert_ids, device=device), w1, w2, w3)
        converted.append(layer)
    return converted


def install_speculative_cache(ep_layers, pool_plan: np.ndarray, pool_weights, slots: int, margin: float,
                              decay: float, min_gain: float = 0.0) -> list[SpecEPMoELayer]:
    """Convert every AutoEP layer, start its cache with the first ``slots`` pool experts, and chain the layers
    so that each one speculates for the next. Layer 0 has no predecessor and keeps its initial cache."""
    side_stream = torch.cuda.Stream()
    converted = []
    for layer, pool_ids, weights in zip(ep_layers, pool_plan, pool_weights):
        layer = SpecEPMoELayer.convert(layer, slots)
        layer.attach_pool(torch.as_tensor(pool_ids), weights, side_stream, margin, decay, min_gain)
        converted.append(layer)
    for layer, next_layer in zip(converted, converted[1:]):
        layer.__dict__["next_layer"] = next_layer
    return converted
