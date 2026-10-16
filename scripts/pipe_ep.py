"""Exp 5: Tutel-style pipelined EP (chunked all2all overlapped with expert compute).

Monkeypatches AutoEPMoELayer.forward. The routed tokens of every rank are split
into `degree` chunks by local-expert group (experts [c*g, (c+1)*g) of every
destination rank form chunk c). All dispatch all2alls are issued async up
front; chunk c's experts run as soon as its dispatch lands, and its combine
all2all is issued async right after, so it overlaps chunk c+1's compute.

Usage (under srun, see scripts/run_pipe.sh):
  python scripts/pipe_ep.py --tokens 4096 1024 256 --modes stock 1 2 4 8 [--compile]
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as tdist
import deepspeed
from torch.profiler import profile, ProfilerActivity, record_function
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from deepspeed.module_inject import auto_ep_layer as ael

if "RANK" not in os.environ:
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
logs = Path(os.environ["LOGS"])

MODEL_ID = "/pscratch/sd/e/eku/spec_ep/models/Qwen3.6-35B-A3B"
PIPE = {"degree": 0}  # 0 -> stock DeepSpeed forward
_stock_forward = ael.AutoEPMoELayer.forward


def print0(msg):
    if rank == 0:
        print(msg, flush=True)


@torch.compiler.disable
def _pipelined_experts(self, routed_input, recv_counts, send_c_l, recv_c_l, degree, side_fn):
    """Dispatch -> experts -> combine, pipelined over `degree` local-expert chunks.

    routed_input rows are already chunk-major (chunk, dest rank, local expert), so every
    chunk's send buffer is a contiguous slice. Returns expert outputs in the same row order.
    `side_fn` (shared experts) runs on the compute stream while the first dispatch is in flight.
    """
    E_loc, group = self.num_local_experts, self.ep_group
    g = E_loc // degree
    H = routed_input.shape[1]
    send_chunks = torch.split(routed_input, [sum(c) for c in send_c_l])
    recv_bufs, d_works = [], []
    with record_function("pipe/dispatch_issue"):
        for c in range(degree):
            rb = routed_input.new_empty((sum(recv_c_l[c]), H))
            d_works.append(tdist.all_to_all_single(rb, send_chunks[c], recv_c_l[c], send_c_l[c],
                                                   group=group, async_op=True))
            recv_bufs.append(rb)
    side = side_fn()

    out = torch.empty_like(routed_input)
    out_chunks = torch.split(out, [sum(c) for c in send_c_l])
    c_works = []
    for c in range(degree):
        d_works[c].wait()
        with record_function("pipe/experts"):
            counts_c = torch.zeros_like(recv_counts)
            counts_c[:, c * g:(c + 1) * g] = recv_counts[:, c * g:(c + 1) * g]
            x_c, perm, aligned, n = ael.permute_by_local_expert(recv_bufs[c], counts_c)
            y_c = self.experts(x_c, aligned)
            y_c = ael.unpermute_by_local_expert(y_c, perm, n)
        c_works.append(tdist.all_to_all_single(out_chunks[c], y_c, send_c_l[c], recv_c_l[c],
                                               group=group, async_op=True))
    for w in c_works:
        w.wait()
    return out, side


def pipelined_forward(self, hidden_states):
    degree = PIPE["degree"]
    if degree == 0 or self.ep_size == 1 or self.folding_group_handles is not None:
        return _stock_forward(self, hidden_states)
    bsz, seqlen, hdim = hidden_states.shape
    x = hidden_states.reshape(-1, hdim)
    with record_function("autoep/router"):
        ro = ael.RouterOutput(*self.router(x, self.expert_bias))
    with torch.no_grad():
        self.tokens_per_expert.add_(ro.num_tokens_per_expert)

    E_loc, ep = self.num_local_experts, self.ep_size
    g = E_loc // degree
    # Sort routed slots by (chunk, global expert) in one pass: chunk-major, rank, local expert.
    sel = ro.selected_experts.reshape(-1)
    key = ((sel % E_loc) // g) * self.num_experts + sel
    token_indices_sorted = torch.argsort(key, stable=True)
    top_scores_sorted = ro.top_scores.view(-1)[token_indices_sorted]
    routed_input = x[token_indices_sorted // self.top_k]
    routed_input = ael.apply_scores_before_experts_if_enabled(routed_input, top_scores_sorted,
                                                              score_apply=self.score_apply)

    send_counts = ro.num_tokens_per_expert.view(ep, E_loc)
    recv_flat = torch.empty_like(send_counts.reshape(-1))
    tdist.all_to_all_single(recv_flat, send_counts.reshape(-1).contiguous(), group=self.ep_group)
    recv_counts = recv_flat.view(ep, E_loc)
    # [degree, ep] split sizes; one host sync for all chunks.
    send_c = send_counts.view(ep, degree, g).sum(-1).t()
    recv_c = recv_counts.view(ep, degree, g).sum(-1).t()
    send_c_l, recv_c_l = torch.stack((send_c, recv_c)).cpu().tolist()

    side_fn = (lambda: self._shared_out(x, hidden_states)) if PIPE.get("overlap_shared") else (lambda: None)
    expert_output, shared = _pipelined_experts(self, routed_input, recv_counts, send_c_l, recv_c_l, degree,
                                               side_fn)

    if self.combine_impl == "fused_weighted_sum":
        output = ael.fused_token_ops.fused_weighted_restore(
            expert_output, top_scores=ro.top_scores, token_indices_sorted=token_indices_sorted,
            top_k=self.top_k, shape=(bsz, seqlen, hdim))
    else:
        output = ael.combine_from_routed(
            expert_output, top_scores=ro.top_scores, token_indices_sorted=token_indices_sorted,
            top_k=self.top_k, score_apply=self.score_apply, combine_impl=self.combine_impl,
            shape=(bsz, seqlen, hdim))
    if shared is None:
        return self._finalize_output(output, x, hidden_states, hdim)
    return _finalize_with_shared(self, output, shared, hdim)


def _shared_out(self, x, hidden_states):
    """Shared-expert branch of AutoEPMoELayer._finalize_output, computed up front."""
    if self.shared_experts is None:
        return None
    inp = x if (self.moe_output_shape == "flat" or self.shared_experts_gate is not None) else hidden_states
    out = self.shared_experts(inp)
    if self.shared_experts_gate is not None:
        out = torch.sigmoid(self.shared_experts_gate(inp)) * out
    return out


def _finalize_with_shared(self, output, shared, hdim):
    if self.moe_output_shape == "flat":
        output = output.reshape(-1, hdim)
    output = output + shared.reshape_as(output)
    logits, self._cached_router_logits = self._cached_router_logits, None
    return (output, logits) if self.return_router_logits else output


ael.AutoEPMoELayer._shared_out = _shared_out


def load_engine(compile_):
    model = Qwen3_5MoeForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=None,
                                                  attn_implementation="sdpa")
    model.config.use_cache = False
    with open("configs/qwen_ep8.json") as f:
        cfg = json.load(f)
    cfg["expert_parallel"]["autoep_size"] = world_size
    engine, *_ = deepspeed.initialize(model=model, config=cfg)
    engine.eval()
    if compile_:
        engine.compile()
    return engine


def get_batch(tok, n, dev):
    text = " ".join(Path("data/short_text.txt").read_text(encoding="utf-8").split())
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
    ids = ids[:, rank * n:(rank + 1) * n]
    assert ids.shape[1] == n, "need more text"
    return {"input_ids": ids.to(dev), "attention_mask": torch.ones_like(ids).to(dev)}


def timed(engine, batch, iters):
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        tdist.barrier()
        t0 = time.perf_counter()
        out = engine(**batch, use_cache=False)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return ts, out


def kernel_breakdown(engine, batch, trace_path=None):
    """GPU kernel timeline stats for one forward (ms): nccl busy, compute busy, their overlap, span."""
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        engine(**batch, use_cache=False)
        torch.cuda.synchronize()
    tmp = logs / f"trace_rank{rank}.json"
    p.export_chrome_trace(str(tmp))
    evs = [e for e in json.loads(tmp.read_text())["traceEvents"]
           if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    if trace_path is None:
        tmp.unlink()
    else:
        tmp.rename(trace_path)

    def union(iv):
        iv.sort()
        out, cs, ce = [], None, None
        for s, e in iv:
            if cs is None or s > ce:
                if cs is not None:
                    out.append((cs, ce))
                cs, ce = s, e
            else:
                ce = max(ce, e)
        if cs is not None:
            out.append((cs, ce))
        return out

    nccl = union([(e["ts"], e["ts"] + e["dur"]) for e in evs if "nccl" in e["name"].lower()])
    comp = union([(e["ts"], e["ts"] + e["dur"]) for e in evs if "nccl" not in e["name"].lower()])
    busy = lambda iv: sum(e - s for s, e in iv) / 1e3
    allu = union(nccl + comp)
    ov = busy(nccl) + busy(comp) - busy(allu)
    span = (max(e for _, e in allu) - min(s for s, _ in allu)) / 1e3 if allu else 0.0
    return {"nccl_busy_ms": busy(nccl), "compute_busy_ms": busy(comp), "overlap_ms": ov,
            "gpu_idle_ms": span - busy(allu), "span_ms": span}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096, 1024, 256])
    ap.add_argument("--modes", nargs="+", default=["stock", "1", "2", "4", "8"])
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    ael.AutoEPMoELayer.forward = pipelined_forward
    engine = load_engine(args.compile)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    results = []
    with torch.inference_mode():
        for n in args.tokens:
            batch = get_batch(tok, n, engine.device)
            ref = None
            for mode in args.modes:
                PIPE["degree"] = 0 if mode == "stock" else int(mode.rstrip("s"))
                PIPE["overlap_shared"] = mode.endswith("s")
                timed(engine, batch, 3)  # warmup (+ recompiles)
                ts, out = timed(engine, batch, args.iters)
                logits = out.logits[0]
                if ref is None:
                    ref = logits.clone()
                    maxdiff, agree = 0.0, 1.0
                else:
                    maxdiff, hits = 0.0, 0
                    for a, b in zip(logits.split(512), ref.split(512)):
                        maxdiff = max(maxdiff, (a.float() - b.float()).abs().max().item())
                        hits += (a.argmax(-1) == b.argmax(-1)).sum().item()
                    agree = hits / logits.shape[0]
                del out, logits
                trace = logs / f"trace_T{n}_{mode}_{'c' if args.compile else 'e'}_r{rank}.json" \
                    if rank in (0, 4) and args.trace else None
                bd = kernel_breakdown(engine, batch, trace)
                med = torch.tensor([statistics.median(ts)], device=engine.device)
                tdist.all_reduce(med, op=tdist.ReduceOp.MAX)
                row = {"tokens_per_gpu": n, "mode": mode, "compile": args.compile,
                       "median_ms": med.item() * 1e3, "min_ms": min(ts) * 1e3,
                       "max_abs_logit_diff": maxdiff, "argmax_agree": agree, **bd}
                results.append(row)
                print0(json.dumps(row))
            del ref
            torch.cuda.empty_cache()
    if rank == 0:
        tag = "compiled" if args.compile else "eager"
        (logs / f"results_{tag}.json").write_text(json.dumps(results, indent=1))
    tdist.barrier()
    tdist.destroy_process_group()


if __name__ == "__main__":
    main()
