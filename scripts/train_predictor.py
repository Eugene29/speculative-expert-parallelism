"""
Plan idea 2: train a small predictor of a layer's routing from the activation *before* that layer's
attention, and compare it with applying the layer's own router to the same activation.

Uses the activations saved by `bench_ep.py --record-routing --save-hidden-layers ...` in a
forward-mode run. The last rank's sequences are held out for testing. The saved activation is
post_attention_layernorm(layer input), i.e. exactly what the training-free `pre-attention`
predictor feeds to the router, so the two are compared on equal input.

Needs one GPU; a few minutes.
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

NUM_EXPERTS, TOP_K = 256, 8
BUDGETS = (8, 16, 32)


def recall(scores: torch.Tensor, true: torch.Tensor) -> list[float]:
    """Share of the true top-8 inside the top-P scored experts, for each budget."""
    ranked = scores.topk(max(BUDGETS), dim=-1).indices
    member = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, true, True)
    return [member.gather(1, ranked[:, :p]).sum().item() / true.numel() for p in BUDGETS]


def train(model, x, y, epochs: int, batch_size: int = 4096) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps = epochs * (len(x) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=steps)
    for _ in range(epochs):
        for index in torch.randperm(len(x), device=x.device).split(batch_size)[:-1]:
            target = torch.zeros(len(index), NUM_EXPERTS, device=x.device).scatter_(1, y[index], 1.0)
            loss = F.binary_cross_entropy_with_logits(model(x[index].float()), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    files = [np.load(p) for p in sorted(glob.glob(os.path.join(args.run_dir, "routing_rank*.npz")))]
    layers = sorted(int(k.split("_")[1]) for k in files[0].files if k.startswith("hidden_"))
    report = {}
    print("| layer | predictor | " + " | ".join(f"P={p}" for p in BUDGETS) + " |\n|---|---|" + "---|" * len(BUDGETS))
    for layer in layers:

        def load(group, key, index=None):
            arrays = [f[key] if index is None else f[key][index] for f in group]
            return torch.from_numpy(np.concatenate(arrays)).cuda()

        train_x, test_x = load(files[:-1], f"hidden_{layer}"), load(files[-1:], f"hidden_{layer}")
        train_y, test_y = load(files[:-1], "true", layer).long(), load(files[-1:], "true", layer).long()
        router_top = load(files[-1:], "pred_pre", layer).long()  # the router's own ranking of this input

        # The training-free predictor only provides a ranking: turn it into scores for recall().
        router_scores = torch.zeros(len(test_x), NUM_EXPERTS, device="cuda")
        router_scores.scatter_(1, router_top, torch.arange(router_top.shape[1], 0, -1, device="cuda").float().expand_as(router_top))
        rows = {"router on pre-attention input (no training)": recall(router_scores, test_y)}

        hidden = train_x.shape[1]
        candidates = {
            "linear probe": torch.nn.Linear(hidden, NUM_EXPERTS),
            "MLP 2048-1024-256": torch.nn.Sequential(torch.nn.Linear(hidden, 1024), torch.nn.GELU(),
                                                     torch.nn.Linear(1024, NUM_EXPERTS)),
        }
        for name, model in candidates.items():
            torch.manual_seed(0)
            model.cuda()
            train(model, train_x, train_y, args.epochs)
            with torch.no_grad():
                rows[name] = recall(torch.cat([model(chunk.float()) for chunk in test_x.split(16384)]), test_y)
        report[layer] = rows
        for name, values in rows.items():
            print(f"| {layer} | {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |", flush=True)

    with open(os.path.join(args.run_dir, "predictor.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
