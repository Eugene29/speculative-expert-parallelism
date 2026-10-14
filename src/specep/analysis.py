"""Offline analysis of routing traces: how predictable is routing, and what would caching experts buy?

Everything here works on the arrays written by RoutingRecorder and is independent of how many
ranks recorded them: sequences are pooled and re-dealt to simulated ranks, so any EP size, node
count and data sharding can be studied from one recording.

Terminology for the simulation. Each simulated rank owns ``E / R`` *home* experts (contiguous
blocks, as in AutoEP) and has ``c`` *cache* slots that hold copies of other ranks' experts. An
expert assignment is *remote* when its expert is neither home nor cached on the token's rank;
remote assignments are what the dispatch/combine all-to-all carries.
"""

from dataclasses import dataclass

import numpy as np

TOP_K = 8
NUM_EXPERTS = 256


@dataclass
class Trace:
    """Pooled routing trace. Token axis is ordered sequence-major: token = seq * seq_len + pos."""
    true: np.ndarray  # [L, N, K]
    pred: dict[str, np.ndarray]  # predictor name -> [L, N, P], best first; -1 where unavailable
    domains: np.ndarray  # [num_seqs]
    seq_len: int

    @property
    def num_layers(self) -> int:
        return self.true.shape[0]

    @property
    def num_seqs(self) -> int:
        return len(self.domains)


def load_forward_trace(paths: list[str]) -> Trace:
    """Pool the per-rank files of one forward-mode run."""
    files = [np.load(p) for p in paths]
    seq_len = int(files[0]["shapes"][0, 1])
    return Trace(
        true=np.concatenate([f["true"] for f in files], axis=1),
        pred={
            "prev-layer": np.concatenate([f["pred_prev"] for f in files], axis=1),
            "pre-attention": np.concatenate([f["pred_pre"] for f in files], axis=1),
        },
        domains=np.concatenate([f["domains"] for f in files]),
        seq_len=seq_len,
    )


def membership(ids: np.ndarray) -> np.ndarray:
    """[N, P] expert ids -> [N, E] bool."""
    out = np.zeros((ids.shape[0], NUM_EXPERTS), dtype=bool)
    np.put_along_axis(out, ids.astype(np.int64), True, axis=1)
    return out


# ---------------------------------------------------------------------------
# 1. Per-token predictability
# ---------------------------------------------------------------------------


def recall_by_layer(trace: Trace, budgets=(8, 16, 32, 64)) -> dict[str, np.ndarray]:
    """Fraction of a token's true top-8 found in its top-``budget`` prediction: ``{name: [L, len(budgets)]}``.

    Besides the two recorded predictors this evaluates two baselines that need no activation:
    ``popular`` (the layer's globally most used experts) and ``prev-token`` (the experts the
    previous token of the same sequence used in this layer; budget 8 only).
    """
    L, N, _ = trace.true.shape
    names = list(trace.pred) + ["popular", "prev-token"]
    out = {name: np.full((L, len(budgets)), np.nan) for name in names}
    first_of_seq = np.arange(N) % trace.seq_len == 0
    for layer in range(L):
        true = membership(trace.true[layer])
        for name, pred in trace.pred.items():
            if pred[layer, 0, 0] < 0:
                continue
            for j, budget in enumerate(budgets):
                hits = np.take_along_axis(true, pred[layer, :, :budget].astype(np.int64), axis=1)
                out[name][layer, j] = hits.sum() / (N * TOP_K)
        order = np.argsort(-true.sum(axis=0))
        for j, budget in enumerate(budgets):
            out["popular"][layer, j] = true[:, order[:budget]].sum() / (N * TOP_K)
        same = (true[1:] & true[:-1]).sum(axis=1)[~first_of_seq[1:]]
        out["prev-token"][layer, 0] = same.mean() / TOP_K
    return out


# ---------------------------------------------------------------------------
# 2. Popularity
# ---------------------------------------------------------------------------


def popularity(trace: Trace) -> dict:
    """How concentrated expert usage is, overall and per domain."""
    L, N, _ = trace.true.shape
    counts = np.stack([np.bincount(trace.true[layer].ravel(), minlength=NUM_EXPERTS) for layer in range(L)])
    sorted_share = -np.sort(-counts, axis=1) / counts.sum(axis=1, keepdims=True)
    cumulative = sorted_share.cumsum(axis=1)

    token_domain = np.repeat(trace.domains, trace.seq_len)
    domain_names = sorted(set(trace.domains))
    per_domain = np.stack([
        np.stack([
            np.bincount(trace.true[layer][token_domain == d].ravel(), minlength=NUM_EXPERTS) for layer in range(L)
        ]) for d in domain_names
    ])  # [D, L, E]
    per_domain = per_domain / per_domain.sum(axis=2, keepdims=True)
    top32 = np.argsort(-per_domain, axis=2)[:, :, :32]
    overlap = np.zeros((len(domain_names), len(domain_names)))
    for a in range(len(domain_names)):
        for b in range(len(domain_names)):
            overlap[a, b] = np.mean([len(set(top32[a, l]) & set(top32[b, l])) / 32 for l in range(L)])
    return {
        "counts": counts,
        "share_of_top": {n: cumulative[:, n - 1].mean() for n in (8, 32, 64, 128)},
        "max_over_mean": (counts.max(axis=1) / counts.mean(axis=1)).mean(),
        "domain_names": domain_names,
        "domain_top32_overlap": overlap,
    }


# ---------------------------------------------------------------------------
# 3. Expert-parallel simulation
# ---------------------------------------------------------------------------


def deal_sequences(trace: Trace, num_ranks: int, seqs_per_step: int, sharding: str, seed: int = 0) -> np.ndarray:
    """Sequence ids as ``[steps, ranks, seqs_per_step]``; ``domain`` sharding gives each rank one domain's data."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(trace.num_seqs)
    if sharding == "domain":
        ids = ids[np.argsort(trace.domains[ids], kind="stable")]
    per_rank = len(ids) // num_ranks
    steps = per_rank // seqs_per_step
    by_rank = ids[:num_ranks * per_rank].reshape(num_ranks, per_rank) if sharding == "domain" else \
        ids[:num_ranks * per_rank].reshape(per_rank, num_ranks).T
    return by_rank[:, :steps * seqs_per_step].reshape(num_ranks, steps, seqs_per_step).transpose(1, 0, 2)


def count_matrices(ids: np.ndarray, deal: np.ndarray, seq_len: int) -> np.ndarray:
    """``[L, N, P]`` expert ids -> ``[steps, ranks, L, E]`` assignments per (step, rank, layer, expert)."""
    steps, ranks, seqs = deal.shape
    L = ids.shape[0]
    by_seq = ids.reshape(L, -1, seq_len * ids.shape[2])  # [L, num_seqs, seq_len * P]
    out = np.zeros((steps, ranks, L, NUM_EXPERTS), dtype=np.int64)
    for step in range(steps):
        for rank in range(ranks):
            chunk = by_seq[:, deal[step, rank]].reshape(L, -1).astype(np.int64)
            flat = (chunk + np.arange(L)[:, None] * NUM_EXPERTS).ravel()
            out[step, rank] = np.bincount(flat, minlength=L * NUM_EXPERTS).reshape(L, NUM_EXPERTS)
    return out


def _top_cache(scores: np.ndarray, allowed: np.ndarray, slots: int) -> np.ndarray:
    """Pick the ``slots`` best-scoring allowed experts along the last axis; returns a bool mask."""
    masked = np.where(allowed, scores.astype(np.float64), -1.0)
    chosen = np.argsort(-masked, axis=-1, kind="stable")[..., :slots]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, chosen, True, axis=-1)
    return mask & allowed


def _sticky_cache(scores: np.ndarray, allowed: np.ndarray, slots: int, margin: float,
                  min_gain: float = 0.0) -> np.ndarray:
    """Cache contents over time when an expert is only evicted for one scoring ``margin`` times higher
    and at least ``min_gain`` assignments higher.

    ``scores`` is ``[steps, ranks, L, E]``. Mirrors SpecEPMoELayer.speculate: the best uncached
    experts are paired with the weakest cached ones and swapped while the margin holds.
    """
    current = _top_cache(scores[0], allowed, slots)
    out = np.empty(scores.shape, dtype=bool)
    for step, step_scores in enumerate(scores.astype(np.float64)):
        weakest = np.argsort(np.where(current, step_scores, np.inf), axis=-1, kind="stable")[..., :slots]
        best = np.argsort(-np.where(allowed & ~current, step_scores, -1.0), axis=-1, kind="stable")[..., :slots]
        best_scores = np.take_along_axis(step_scores, best, axis=-1)
        weakest_scores = np.take_along_axis(step_scores, weakest, axis=-1)
        swap = (best_scores > margin * weakest_scores) & (best_scores - weakest_scores > min_gain)
        current = current.copy()
        # A swapped-out expert is cleared and a swapped-in one set; unswapped pairs rewrite what was there.
        np.put_along_axis(current, weakest, ~swap, axis=-1)
        np.put_along_axis(current, best, swap, axis=-1)
        out[step] = current
    return out


def simulate_cache(true_counts: np.ndarray, predicted: dict[str, np.ndarray], slots_list, tasks_per_node: int,
                   home_of: np.ndarray | None = None, sticky_margin: float = 1.5,
                   min_gain: float = 0.0) -> list[dict]:
    """Remote traffic for several cache policies and cache sizes.

    ``true_counts`` and each ``predicted[name]`` are ``[steps, ranks, L, E]``. The first half of
    the steps is used to fit the static policy; every policy is scored on the second half.

    Policies, i.e. what a rank puts in its ``slots`` cache slots at each layer of each step:
        static        the experts most used over the fitting steps (never changes)
        history       the experts this rank used most in the previous step
        <predictor>   the experts with the highest predicted use in this step (speculative)
        <predictor> sticky   the same, but an expert is only evicted by one predicted to be used
                      ``sticky_margin`` times more (what the prototype does, to limit swaps)
        <predictor> gain     sticky, and the swap must also win at least ``min_gain`` assignments
        oracle        the experts this rank will actually use most in this step (upper bound)

    Each row reports ``remote`` (share of assignments leaving the rank), ``inter_node`` (share
    leaving the node, assuming a cached or home copy anywhere on the node can serve the token),
    ``swaps`` (experts loaded per rank per layer per step) and ``imbalance`` (max over mean of the
    assignments each rank computes).
    """
    steps, ranks, L, E = true_counts.shape
    if home_of is None:
        home_of = np.arange(E) // (E // ranks)  # [E] or [L, E]
    home_of = np.broadcast_to(home_of, (L, E))
    is_home = home_of[None] == np.arange(ranks)[:, None, None]  # [ranks, L, E]
    node_of_rank = np.arange(ranks) // tasks_per_node
    num_nodes = ranks // tasks_per_node
    fit, score = slice(0, steps // 2), slice(steps // 2, steps)
    truth = true_counts[score]  # [S, ranks, L, E]
    total = truth.sum()

    scores = {
        "static": np.broadcast_to(true_counts[fit].sum(axis=(0, 1))[None, None], truth.shape),
        "history": true_counts[steps // 2 - 1:steps - 1],
        **{name: counts[score] for name, counts in predicted.items()},
        "prev-layer sticky": predicted["prev-layer"][score],
        "prev-layer gain": predicted["prev-layer"][score],
        "oracle": truth,
    }
    rows = []
    for slots in slots_list:
        for policy, policy_scores in scores.items():
            if not slots:
                cached = np.zeros(truth.shape, bool)
            elif policy.endswith("sticky"):
                cached = _sticky_cache(policy_scores, ~is_home, slots, sticky_margin)
            elif policy.endswith("gain"):
                cached = _sticky_cache(policy_scores, ~is_home, slots, sticky_margin, min_gain)
            else:
                cached = _top_cache(policy_scores, ~is_home[None], slots)
            local = is_home[None] | cached  # [S, ranks, L, E]
            on_node = np.stack([local[:, node_of_rank == n].any(axis=1) for n in range(num_nodes)], axis=1)
            stays_on_node = on_node[:, node_of_rank]  # [S, ranks, L, E]
            # Remote assignments are computed by the expert's home rank, the rest by the source rank.
            remote_counts = np.where(local, 0, truth)
            computed = np.where(local, truth, 0).sum(axis=3)  # [S, ranks, L]
            for rank in range(ranks):
                computed[:, rank] += (remote_counts * is_home[rank][None, None]).sum(axis=(1, 3))
            swaps = (cached[1:] & ~cached[:-1]).sum(axis=3).mean() if len(cached) > 1 else 0.0
            rows.append({
                "slots": slots,
                "policy": policy,
                "remote": remote_counts.sum() / total,
                "inter_node": np.where(stays_on_node, 0, truth).sum() / total,
                "swaps": float(swaps),
                "imbalance": float((computed.max(axis=1) / computed.mean(axis=1)).mean()),
            })
            if not slots:
                rows[-1]["policy"] = "none"
                break
    return rows


# ---------------------------------------------------------------------------
# 4. Expert placement
# ---------------------------------------------------------------------------


def balanced_placement(counts: np.ndarray, ranks: int) -> np.ndarray:
    """Per-layer home rank for each expert that evens out load: ``[L, E]`` -> ``[L, E]``.

    Greedy: experts in decreasing popularity go to the least loaded rank that still has room.
    """
    L, E = counts.shape
    capacity = E // ranks
    home = np.zeros((L, E), dtype=np.int64)
    for layer in range(L):
        load, used = np.zeros(ranks), np.zeros(ranks, dtype=int)
        for expert in np.argsort(-counts[layer]):
            candidates = np.where(used < capacity)[0]
            rank = candidates[np.argmin(load[candidates])]
            home[layer, expert] = rank
            load[rank] += counts[layer, expert]
            used[rank] += 1
    return home


def coactivation_placement(true_layer: np.ndarray, ranks: int, seed: int = 0) -> np.ndarray:
    """Group experts that fire for the same tokens onto the same rank: ``[N, K]`` -> ``[E]``.

    Spectral embedding of the co-activation graph, k-means, then an optimal assignment of experts
    to rank slots so that every rank gets exactly ``E / ranks`` experts.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.manifold import SpectralEmbedding

    member = membership(true_layer).astype(np.float32)
    affinity = member.T @ member
    np.fill_diagonal(affinity, 0)
    embedding = SpectralEmbedding(n_components=ranks, affinity="precomputed", random_state=seed).fit_transform(affinity)
    centers = KMeans(n_clusters=ranks, n_init=10, random_state=seed).fit(embedding).cluster_centers_
    distance = ((embedding[:, None] - centers[None])**2).sum(axis=2)  # [E, ranks]
    slots = np.repeat(np.arange(ranks), NUM_EXPERTS // ranks)
    experts, columns = linear_sum_assignment(distance[:, slots])
    home = np.empty(NUM_EXPERTS, dtype=np.int64)
    home[experts] = slots[columns]
    return home


def ranks_per_token(true_layer: np.ndarray, home_of: np.ndarray) -> float:
    """Mean number of distinct ranks a token's top-k experts live on (what a token-major protocol pays for)."""
    homes = np.sort(home_of[true_layer.astype(np.int64)], axis=1)
    return float((1 + (np.diff(homes, axis=1) != 0).sum(axis=1)).mean())
