"""Experiment 2: how well does layer L's router, applied to earlier activations, predict
the experts layer L actually picks?

Variants for layer L (L >= 1):
  A  gate_L(ln_L(h_in_L))      h_in_L = output of layer L-1 (known before attention L)
  B  gate_L(x_{L-1})           x_{L-1} = layer L-1's normed router input (known before L-1's experts)
  C  gate_L(ln_L(h_in_{L-1}))  two layers back

Single process, model spread over the node's GPUs with device_map="auto".
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

MODEL = "/pscratch/sd/e/eku/spec_ep/models/Qwen3.6-35B-A3B"
SEQ_LEN = int(os.environ.get("SEQ_LEN", 4096))
N_SEQ = int(os.environ.get("N_SEQ", 8))
GROUPS = [1, 8, 64, 512, 4096]
K_BUDGETS = [8, 16, 32]
OUT = Path(os.environ.get("OUT", "logs/exp2"))


class Stats:
    def __init__(self):
        self.s = defaultdict(float)  # key -> sum
        self.n = defaultdict(float)  # key -> count

    def add(self, key, val, cnt):
        self.s[key] += float(val)
        self.n[key] += float(cnt)

    def mean(self, key):
        return self.s[key] / max(self.n[key], 1)


def score(stats, name, layer, logits_pred, actual, k):
    """actual: [T, k] true expert ids; logits_pred: [T, E] predicted router logits."""
    T, E = logits_pred.shape
    true_mask = torch.zeros(T, E, dtype=torch.bool, device=actual.device)
    true_mask.scatter_(1, actual, True)
    for kb in K_BUDGETS:
        pred = logits_pred.topk(kb, dim=-1).indices
        hit = true_mask.gather(1, pred).sum().item()       # true experts found in predicted top-kb
        stats.add((name, "tok_recall", kb), hit, T * k)
        if kb == K_BUDGETS[0]:
            stats.add((name, "tok_recall_layer", layer), hit, T * k)
            exact = (true_mask.gather(1, pred).sum(1) == k).sum().item()
            stats.add((name, "tok_exact_set", kb), exact, T)
    # Group level: does the union of predicted top-k cover the tokens' actual assignments?
    pred = logits_pred.topk(k, dim=-1).indices
    for g in GROUPS:
        if T % g:
            continue
        pm = torch.zeros(T // g, E, dtype=torch.bool, device=actual.device)
        pm.scatter_(1, pred.view(T // g, g * k), True)
        tm = true_mask.view(T // g, g, E).any(1)
        covered = (pm.unsqueeze(1) & true_mask.view(T // g, g, E)).sum().item()
        stats.add((name, "grp_assign_recall", g), covered, T * k)       # token-weighted
        stats.add((name, "grp_set_recall", g), (pm & tm).sum().item(), tm.sum().item())
        stats.add((name, "grp_pred_size", g), pm.sum().item(), T // g)
        stats.add((name, "grp_true_size", g), tm.sum().item(), T // g)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen3_5MoeForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto",
                                                  attn_implementation="sdpa")
    model.eval()
    cfg = model.config
    k = cfg.num_experts_per_tok
    layers = model.model.layers
    stats = Stats()
    st = {}  # per-forward scratch: h_in[L], x[L]

    def layer_pre(L):
        def hook(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            st[("h", L)] = h.reshape(-1, h.shape[-1])
        return hook

    def gate_pre(L):
        def hook(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1])
            st[("x", L)] = x
            actual = torch.nn.functional.linear(x, mod.weight).topk(k, dim=-1).indices
            if L >= 1:
                dev = mod.weight.device
                ln = layers[L].post_attention_layernorm
                preds = {
                    "A_prev_layer_out": ln(st[("h", L)].to(dev)),
                    "B_prev_router_in": st[("x", L - 1)].to(dev),
                }
                if L >= 2:
                    preds["C_two_back"] = ln(st[("h", L - 1)].to(dev))
                for name, inp in preds.items():
                    score(stats, name, L, torch.nn.functional.linear(inp, mod.weight).float(), actual, k)
            # Free activations no longer needed.
            st.pop(("h", L - 2), None)
            st.pop(("x", L - 2), None)
        return hook

    for L, layer in enumerate(layers):
        layer.register_forward_pre_hook(layer_pre(L), with_kwargs=True)
        layer.mlp.gate.register_forward_pre_hook(gate_pre(L))

    text = " ".join(Path("data/long_text.txt").read_text(encoding="utf-8").split())
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    stride = len(ids) // N_SEQ  # spread sequences across the corpus
    dev0 = next(model.parameters()).device
    with torch.inference_mode():
        for i in range(N_SEQ):
            chunk = ids[i * stride: i * stride + SEQ_LEN].unsqueeze(0).to(dev0)
            model(input_ids=chunk, use_cache=False, logits_to_keep=1)
            st.clear()
            print(f"seq {i} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    res = {"|".join(map(str, key)): stats.mean(key) for key in stats.s}
    (OUT / "pred_acc.json").write_text(json.dumps(res, indent=1))
    names = ["A_prev_layer_out", "B_prev_router_in", "C_two_back"]
    print(f"\n# Expert prediction accuracy ({N_SEQ} x {SEQ_LEN} tokens, top-{k} of {cfg.num_experts})")
    print("| metric | " + " | ".join(names) + " |\n|---|---|---|---|")
    rows = [("tok_recall", kb, f"token recall@{kb}") for kb in K_BUDGETS]
    rows += [("tok_exact_set", 8, "token exact top-8 set")]
    rows += [("grp_assign_recall", g, f"assignment coverage, group={g}") for g in GROUPS]
    rows += [("grp_set_recall", g, f"expert-set recall, group={g}") for g in GROUPS]
    rows += [("grp_pred_size", g, f"#pred experts, group={g}") for g in GROUPS]
    rows += [("grp_true_size", g, f"#true experts, group={g}") for g in GROUPS]
    for m, a, label in rows:
        vals = [stats.mean((n, m, a)) for n in names]
        fmt = "{:.1f}" if "size" in m else "{:.3f}"
        print(f"| {label} | " + " | ".join(fmt.format(v) for v in vals) + " |")
    print("\n# Per-layer token recall@8 (variant A)")
    print(" ".join(f"L{L}:{stats.mean(('A_prev_layer_out', 'tok_recall_layer', L)):.2f}"
                   for L in range(1, len(layers))))


if __name__ == "__main__":
    main()
