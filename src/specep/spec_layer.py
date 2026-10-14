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

import numpy as np
import torch
from deepspeed.moe.ep_experts import GroupedExperts
from deepspeed.moe.ep_repack import repack_expert_weights
from deepspeed.module_inject.auto_ep_layer import (AutoEPMoELayer, RouterOutput, _AllToAllV,
                                                   _split_plan_from_expert_counts,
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
    """AutoEPMoELayer plus a cache of replicated remote experts."""

    @classmethod
    def convert(cls, layer: AutoEPMoELayer, slots: int) -> "SpecEPMoELayer":
        """Turn an AutoEP layer that is already on its GPU into a SpecEP layer with an empty cache."""
        if layer.ep_size == 1 or layer.folding_group_handles is not None:
            raise ValueError("the expert cache needs plain expert parallelism with ep_size > 1")
        device = layer.experts.w1.device
        layer.__class__ = cls
        layer.cache_slots = slots
        layer.cache = GroupedExperts(dim=layer.hidden_size, hidden_dim=layer.experts.w1.shape[1], num_experts=slots,
                                     use_grouped_mm=layer.experts.use_grouped_mm).to(device, layer.experts.w1.dtype)
        layer.cache.use_triton_grouped_mm = layer.experts.use_triton_grouped_mm
        layer.cache.requires_grad_(False)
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

    def attach_pool(self, pool_ids: torch.Tensor, pool_weights, side_stream, margin: float, decay: float) -> None:
        """Enable speculative fills from a pinned host pool holding experts ``pool_ids``.

        ``margin``: a predicted expert replaces a cached one only if its score is more than
        ``margin`` times higher, which keeps near-ties from churning the cache.
        ``decay``: scores are an exponential moving average of predicted use; 0 trusts only the
        current step (large batches), values near 1 behave like a frequency/recency cache (decode).
        """
        device = self.slot_of.device
        self.pool = pool_weights
        self.side_stream = side_stream
        self.margin, self.decay = margin, decay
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
            counts = torch.bincount(predicted.reshape(-1), minlength=self.num_experts)
            self.score.mul_(self.decay).add_(counts)

            # Pair the best uncached pool experts with the weakest cached ones and swap while it pays.
            candidates = self.score.masked_fill(self.pool_index < 0, -1.0)
            candidates[self.expert_in_slot] = -1.0
            best_scores, best_experts = candidates.topk(self.cache_slots)
            weakest_scores, weakest_slots = self.score[self.expert_in_slot].sort()
            swap = (best_scores > self.margin * weakest_scores) & (best_scores > 0)
            # One host sync; it also guarantees earlier readers of this cache have finished.
            slots, pool_rows = torch.stack((weakest_slots, self.pool_index[best_experts]))[:, swap].tolist()
            if not slots:
                return
            with torch.cuda.stream(self.side_stream):
                for slot, row in zip(slots, pool_rows):
                    for cached, pooled in zip((self.cache.w1, self.cache.w2, self.cache.w3), self.pool):
                        cached[slot].copy_(pooled[row], non_blocking=True)
            self._fill_pending = True

            slots, experts = weakest_slots[swap], best_experts[swap]
            self.slot_of[self.expert_in_slot[slots]] = -1
            self.slot_of[experts] = slots
            self.expert_in_slot[slots] = experts
            self.swaps += len(slots)

    @torch.no_grad()
    def fill(self, slots: torch.Tensor, expert_ids: torch.Tensor, w1, w2, w3) -> None:
        """Load experts ``expert_ids`` into cache ``slots``, evicting whatever those slots held."""
        self.slot_of[self.slot_of.unsqueeze(1).eq(slots).any(dim=1)] = -1
        self.cache.w1[slots] = w1
        self.cache.w2[slots] = w2
        self.cache.w3[slots] = w3
        self.slot_of[expert_ids] = slots

    def forward(self, hidden_states: torch.Tensor):
        if not self.cache_enabled:
            return super().forward(hidden_states)

        bsz, seqlen, hdim = hidden_states.shape
        x = hidden_states.reshape(-1, hdim)  # [T, H]
        with record_function("autoep/router"):
            ro = RouterOutput(*self.router(x, self.expert_bias))
        with torch.no_grad():
            self.tokens_per_expert.add_(ro.num_tokens_per_expert)
        if self.next_layer is not None:
            self.next_layer.speculate(x)
        if self._fill_pending:
            # Experts fetched for this layer must have landed before the cache is read.
            torch.cuda.current_stream().wait_stream(self.side_stream)
            self._fill_pending = False

        # Order the T*K assignments as [cached, by slot | everything else, by global expert id].
        with record_function("specep/partition"):
            experts = ro.selected_experts.reshape(-1)
            slots = self.slot_of[experts]
            key = torch.where(slots >= 0, slots, self.cache_slots + experts)
            order = torch.argsort(key, stable=True)
            counts = torch.bincount(key, minlength=self.cache_slots + self.num_experts).to(torch.int32)
            cache_counts, routed_counts = counts[:self.cache_slots], counts[self.cache_slots:]
            num_cached = int(cache_counts.sum())
            cached_idx, routed_idx = order[:num_cached], order[num_cached:]
            first_home = self.ep_rank * self.num_local_experts
            num_home = routed_counts[first_home:first_home + self.num_local_experts].sum()
            self.served += torch.stack((cache_counts.sum(), num_home, routed_counts.sum() - num_home))
        flat_scores = ro.top_scores.reshape(-1)

        # Everything not cached takes the ordinary AutoEP route (home experts included).
        routed = apply_scores_before_experts_if_enabled(x[routed_idx // self.top_k], flat_scores[routed_idx],
                                                        score_apply=self.score_apply)
        with record_function("autoep/split_plan"):
            plan = _split_plan_from_expert_counts(routed_counts, self.ep_size, self.num_local_experts, self.ep_group)
        with record_function("autoep/dispatch_a2a"):
            routed = _AllToAllV.apply(self.ep_group, routed, plan.input_splits, plan.output_splits)
        with record_function("autoep/experts"):
            routed, perm, aligned_counts, n_tokens = permute_by_local_expert(routed, plan.local_counts_by_source)
            routed = unpermute_by_local_expert(self.experts(routed, aligned_counts), perm, n_tokens)
        with record_function("autoep/combine_a2a"):
            routed = _AllToAllV.apply(self.ep_group, routed, plan.output_splits, plan.input_splits)

        # Cached assignments never leave this rank.
        with record_function("specep/cached_experts"):
            cached = x.new_empty((0, hdim))
            if num_cached:
                cached = apply_scores_before_experts_if_enabled(x[cached_idx // self.top_k], flat_scores[cached_idx],
                                                                score_apply=self.score_apply)
                cached, perm, aligned_counts, n_tokens = permute_by_local_expert(cached, cache_counts)
                cached = unpermute_by_local_expert(self.cache(cached, aligned_counts), perm, n_tokens)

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
                              decay: float) -> list[SpecEPMoELayer]:
    """Convert every AutoEP layer, start its cache with the first ``slots`` pool experts, and chain the layers
    so that each one speculates for the next. Layer 0 has no predecessor and keeps its initial cache."""
    side_stream = torch.cuda.Stream()
    converted = []
    for layer, pool_ids, weights in zip(ep_layers, pool_plan, pool_weights):
        layer = SpecEPMoELayer.convert(layer, slots)
        layer.attach_pool(torch.as_tensor(pool_ids), weights, side_stream, margin, decay)
        converted.append(layer)
    for layer, next_layer in zip(converted, converted[1:]):
        layer.__dict__["next_layer"] = next_layer
    return converted
