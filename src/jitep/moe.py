"""Speculative just-in-time expert loading for Qwen3.5/3.6 MoE (inference only).

Layout (2 nodes x 4 GPUs, 256 experts/layer):
  * rank r owns experts [32r, 32r+32) (same as DeepSpeed AutoEP EP8).
  * its "mirror" experts are the ones owned by its peer on the other node,
    peer = r ^ 4, i.e. experts [32*peer, 32*peer+32).
  * tokens are only dispatched inside a node: expert e goes to local GPU
    (e % 128) // 32, which holds e either as owned or as a mirror.

Modes:
  a2a       baseline, token all-to-all over all 8 GPUs (inter-node traffic).
  resident  upper bound, mirrors permanently on GPU (EP4 per node, DP=2).
  cpu       exp 3, mirrors prefetched JIT from pinned host memory.
  remote    exp 4, mirrors prefetched JIT from the peer GPU on the other node.

Prediction for layer L: layer L's router (with layer L's post-attention norm)
applied to a residual-stream state of layer L-1:
  mid  the post-attention residual of layer L-1 (before its MoE) -> overlaps MoE L-1 + attn L
  out  the output of layer L-1 (input of layer L)                -> overlaps attn L only
"""
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

E, K = 256, 8
NODE_GPUS = 4
EPR = 32  # experts per rank


def gmm_swiglu(x, w_gu, w_d, counts):
    """SwiGLU experts with grouped GEMM. w_gu [E,2I,H], w_d [E,H,I] (HF layout)."""
    if x.shape[0] == 0:
        return x.new_empty(0, w_d.shape[1])
    offs = torch.cumsum(counts, 0, dtype=torch.int32)
    gu = torch._grouped_mm(x, w_gu.transpose(-2, -1), offs=offs)
    g, u = gu.chunk(2, dim=-1)
    return torch._grouped_mm(F.silu(g) * u, w_d.transpose(-2, -1), offs=offs)


def contiguous_runs(idx):
    """[1,2,3,7,8] -> [(1,4),(7,9)]"""
    runs, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            runs.append((start, prev + 1))
            start = prev = i
    if start is not None:
        runs.append((start, prev + 1))
    return runs


class Runtime:
    def __init__(self, rank, world, dev, n_layers):
        assert world == 8
        self.rank, self.dev, self.n_layers = rank, dev, n_layers
        self.node, self.lidx = rank // NODE_GPUS, rank % NODE_GPUS
        self.peer = rank ^ NODE_GPUS
        self.mirror_lo = EPR * self.peer
        self.mode, self.predict = "a2a", "mid"

        # Every rank must create every group in the same order.
        self.node_group = None
        for n in range(2):
            g = dist.new_group(list(range(n * 4, n * 4 + 4)))
            if n == self.node:
                self.node_group = g
        self.pf_group = self.miss_group = None
        for l in range(4):
            g1 = dist.new_group([l, l + 4])
            g2 = dist.new_group([l, l + 4])
            if l == self.lidx:
                self.pf_group, self.miss_group = g1, g2

        self.copy_stream = torch.cuda.Stream(dev)
        self.pending_timing = []
        self.moes = []
        self.reset_stats()

    def reset_stats(self):
        self.stats = defaultdict(float)

    # ---- slot buffers (2 layers in flight) ----
    def alloc_slots(self, gu_shape, d_shape, dtype):
        self.slot_gu = [torch.empty((EPR, *gu_shape), dtype=dtype, device=self.dev) for _ in range(2)]
        self.slot_d = [torch.empty((EPR, *d_shape), dtype=dtype, device=self.dev) for _ in range(2)]

    def begin_forward(self):
        self.loaded = {}   # layer -> host bool[32] of mirrors prefetched
        self.ready = {}    # layer -> cuda event

    # ---- prefetch ----
    @torch.no_grad()
    def prefetch(self, L, h):
        if self.mode not in ("cpu", "remote") or L >= self.n_layers:
            return
        moe = self.moes[L]
        x = moe.post_ln(h).reshape(-1, h.shape[-1])
        idx = F.linear(x, moe.gate_w).topk(K, dim=-1).indices
        mask = torch.zeros(E, dtype=torch.int32, device=self.dev)
        mask[idx.flatten()] = 1
        dist.all_reduce(mask, op=dist.ReduceOp.MAX, group=self.node_group)
        req = mask[self.mirror_lo:self.mirror_lo + EPR]
        buf = L % 2
        cs = self.copy_stream
        cs.wait_stream(torch.cuda.current_stream(self.dev))  # buffer free once MoE L-2 is done

        if self.mode == "cpu":
            req_h = req.bool().cpu()
            with torch.cuda.stream(cs):
                for a, b in contiguous_runs(req_h.nonzero().flatten().tolist()):
                    self.slot_gu[buf][a:b].copy_(moe.cpu_gu[a:b], non_blocking=True)
                    self.slot_d[buf][a:b].copy_(moe.cpu_d[a:b], non_blocking=True)
        else:
            peer_req = torch.empty_like(req)
            self._p2p([(req, peer_req)], self.pf_group)
            both = torch.cat([req, peer_req]).bool().cpu()
            req_h, peer_req_h = both[:EPR], both[EPR:]
            with torch.cuda.stream(cs):
                self._exchange(moe, buf, req_h, peer_req_h, self.pf_group)
        ev = torch.cuda.Event()
        ev.record(cs)
        self.loaded[L], self.ready[L] = req_h, ev
        self.stats["prefetched"] += int(req_h.sum())

    def _p2p(self, pairs, group):
        ops = []
        for send, recv in pairs:
            if send is not None and send.numel():
                ops.append(dist.P2POp(dist.isend, send, self.peer, group))
            if recv is not None and recv.numel():
                ops.append(dist.P2POp(dist.irecv, recv, self.peer, group))
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()

    def _exchange(self, moe, buf, want_h, give_h, group):
        """Receive mirrors `want_h` from peer while sending owned experts `give_h` to it."""
        want = want_h.nonzero().flatten().to(self.dev)
        give = give_h.nonzero().flatten().to(self.dev)
        s_gu = moe.own_gu.index_select(0, give) if give.numel() else None
        s_d = moe.own_d.index_select(0, give) if give.numel() else None
        r_gu = moe.own_gu.new_empty((want.numel(), *moe.own_gu.shape[1:]))
        r_d = moe.own_d.new_empty((want.numel(), *moe.own_d.shape[1:]))
        self._p2p([(s_gu, r_gu), (s_d, r_d)], group)
        if want.numel():
            self.slot_gu[buf].index_copy_(0, want, r_gu)
            self.slot_d[buf].index_copy_(0, want, r_d)

    # ---- called by the MoE layer once the true routing is known ----
    @torch.no_grad()
    def ensure_loaded(self, L, idx):
        moe = self.moes[L]
        buf = L % 2
        mask = torch.zeros(E, dtype=torch.int32, device=self.dev)
        mask[idx.flatten()] = 1
        dist.all_reduce(mask, op=dist.ReduceOp.MAX, group=self.node_group)
        need = mask[self.mirror_lo:self.mirror_lo + EPR]
        if L in self.ready:
            torch.cuda.current_stream(self.dev).wait_event(self.ready[L])
        loaded = self.loaded.get(L, torch.zeros(EPR, dtype=torch.bool))

        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        if self.mode == "cpu":
            need_h = need.bool().cpu()
            miss_h = need_h & ~loaded
            for a, b in contiguous_runs(miss_h.nonzero().flatten().tolist()):
                self.slot_gu[buf][a:b].copy_(moe.cpu_gu[a:b], non_blocking=True)
                self.slot_d[buf][a:b].copy_(moe.cpu_d[a:b], non_blocking=True)
        else:
            # peer also needs to know what we are missing (and vice versa)
            peer_loaded = torch.empty(EPR, dtype=torch.int32, device=self.dev)
            peer_need = torch.empty_like(need)
            lt = loaded.to(self.dev, torch.int32)
            self._p2p([(need, peer_need), (lt, peer_loaded)], self.miss_group)
            h = torch.cat([need, peer_need, peer_loaded]).bool().cpu()
            need_h, peer_need_h, peer_loaded_h = h[:EPR], h[EPR:2 * EPR], h[2 * EPR:]
            miss_h = need_h & ~loaded
            self._exchange(moe, buf, miss_h, peer_need_h & ~peer_loaded_h, self.miss_group)
        t1.record()
        self.pending_timing.append((t0, t1))

        s = self.stats
        s["needed"] += int(need_h.sum())
        s["hit"] += int((need_h & loaded).sum())
        s["missed"] += int(miss_h.sum())
        s["miss_layers"] += int(miss_h.any())

    def flush_timing(self):
        torch.cuda.synchronize(self.dev)
        self.stats["miss_ms"] += sum(a.elapsed_time(b) for a, b in self.pending_timing)
        self.pending_timing = []



class JitMoE(nn.Module):
    """Drop-in replacement for Qwen3_5MoeSparseMoeBlock."""

    def __init__(self, rt: Runtime, L, block, post_ln, gu_all, d_all):
        super().__init__()
        self.rt, self.L = rt, L
        self.gate_w = block.gate.weight
        self.shared_expert = block.shared_expert
        self.shared_expert_gate = block.shared_expert_gate
        self.post_ln = post_ln
        r, p = rt.rank, rt.peer
        self.own_gu = gu_all[EPR * r:EPR * (r + 1)].to(rt.dev).contiguous()
        self.own_d = d_all[EPR * r:EPR * (r + 1)].to(rt.dev).contiguous()
        self.cpu_gu = gu_all[EPR * p:EPR * (p + 1)].contiguous().pin_memory()
        self.cpu_d = d_all[EPR * p:EPR * (p + 1)].contiguous().pin_memory()
        self.res_gu = self.res_d = None

    def make_resident(self, on):
        if on:
            self.res_gu = self.cpu_gu.to(self.rt.dev)
            self.res_d = self.cpu_d.to(self.rt.dev)
        else:
            self.res_gu = self.res_d = None

    def forward(self, hidden):
        rt = self.rt
        B, S, H = hidden.shape
        x = hidden.reshape(-1, H)
        logits = F.linear(x, self.gate_w)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        topv, idx = probs.topk(K, dim=-1)
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)

        if rt.mode in ("cpu", "remote"):
            rt.ensure_loaded(self.L, idx)
            m_gu, m_d = rt.slot_gu[self.L % 2], rt.slot_d[self.L % 2]
        elif rt.mode == "resident":
            m_gu, m_d = self.res_gu, self.res_d
        else:
            m_gu = m_d = None

        out = self._route(x, idx, topv, m_gu, m_d)
        shared = self.shared_expert(x) * torch.sigmoid(self.shared_expert_gate(x))
        return (out + shared).reshape(B, S, H)

    def _route(self, x, idx, w, m_gu, m_d):
        rt = self.rt
        T, H = x.shape
        flat = idx.flatten()
        if rt.mode == "a2a":
            G, NV, group = 8, EPR, None
            dest, v = flat // EPR, flat % EPR
        else:
            G, NV, group = 4, 2 * EPR, rt.node_group
            dest = (flat % 128) // EPR
            v = (flat // 128 != rt.node).long() * EPR + flat % EPR
        key = dest * NV + v
        order = torch.argsort(key, stable=True)
        cnt = torch.bincount(key, minlength=G * NV)
        cnt_recv = torch.empty_like(cnt)
        dist.all_to_all_single(cnt_recv, cnt, group=group)
        h = torch.cat([cnt.view(G, NV).sum(1), cnt_recv]).cpu()
        send_splits = h[:G].tolist()
        cr = h[G:].view(G, NV)
        recv_splits = cr.sum(1).tolist()
        per_v = cr.sum(0)

        if rt.mode == "a2a":  # inter-node bytes (dispatch + combine)
            peer_node = 1 - rt.node
            rt.stats["a2a_internode_tokens"] += sum(send_splits[4 * peer_node:4 * peer_node + 4]) * 2

        tok = order // K
        xs = x[tok]
        xr = x.new_empty(sum(recv_splits), H)
        dist.all_to_all_single(xr, xs, recv_splits, send_splits, group=group)
        vlab = torch.repeat_interleave(torch.arange(NV, device=x.device).repeat(G), cr.flatten().to(x.device))
        perm = torch.argsort(vlab, stable=True)
        xe = xr[perm]
        n_own = int(per_v[:EPR].sum())
        ye = torch.cat([
            gmm_swiglu(xe[:n_own], self.own_gu, self.own_d, per_v[:EPR].to(x.device)),
            gmm_swiglu(xe[n_own:], m_gu, m_d, per_v[EPR:].to(x.device)) if NV > EPR else xe[n_own:],
        ])
        yr = torch.empty_like(xr)
        yr[perm] = ye
        yb = torch.empty_like(xs)
        dist.all_to_all_single(yb, yr, send_splits, recv_splits, group=group)
        out = torch.zeros(T, H, dtype=torch.float, device=x.device)
        out.index_add_(0, tok, yb.float() * w.flatten()[order, None].float())
        return out.to(x.dtype)


class PredictNorm(nn.Module):
    """Wraps layer L-1's post-attention norm to fire the prefetch for layer L ('mid')."""

    def __init__(self, rt, next_L, norm):
        super().__init__()
        self.rt, self.next_L, self.norm = rt, next_L, norm

    def forward(self, x):
        if self.rt.predict == "mid":
            self.rt.prefetch(self.next_L, x)
        return self.norm(x)


def install(model, rt):
    """Replace every MoE block of a CPU-loaded model; returns nothing. Call before model.to(dev)."""
    layers = model.model.layers
    for L, layer in enumerate(layers):
        ex = layer.mlp.experts
        moe = JitMoE(rt, L, layer.mlp, layer.post_attention_layernorm, ex.gate_up_proj.data, ex.down_proj.data)
        if L == 0:
            rt.alloc_slots(moe.own_gu.shape[1:], moe.own_d.shape[1:], moe.own_gu.dtype)
        del ex
        layer.mlp = moe
        rt.moes.append(moe)
    for L, layer in enumerate(layers):
        if L + 1 < len(layers):
            layer.post_attention_layernorm = PredictNorm(rt, L + 1, layer.post_attention_layernorm)
        if L > 0:
            layer.register_forward_pre_hook(
                lambda mod, args, kwargs, L=L: (rt.prefetch(L, args[0] if args else kwargs["hidden_states"])
                                                if rt.predict == "out" else None, None)[1],
                with_kwargs=True)
