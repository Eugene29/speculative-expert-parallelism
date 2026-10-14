"""
Turn the routing trace of a forward-mode run (bench_ep.py --record-routing) into the numbers the
speculative-EP idea depends on. Writes routing_analysis.md and routing_analysis.json.

    1. How well each predictor recovers a token's true top-8 experts.
    2. How concentrated expert usage is, and how much it differs between domains.
    3. Simulated expert parallelism: remote / inter-node traffic, expert swaps and load balance for
       each cache policy, cache size, EP size, step size and data sharding.
    4. Expert placement: load-balancing shuffle and co-activation clustering.

CPU only; runs in a few minutes on a login node.
"""

import argparse
import glob
import json
import os

import numpy as np

from specep import analysis
from specep.analysis import NUM_EXPERTS, TOP_K

BUDGETS = (8, 16, 32, 64)


def table(header: list[str], rows: list[list]) -> list[str]:
    def cell(value):
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows] + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="directory holding routing_rank*.npz of a forward-mode run")
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--tasks-per-node", type=int, default=4)
    parser.add_argument("--seqs-per-step", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--slots", type=int, nargs="+", default=[0, 8, 16, 32, 64])
    parser.add_argument("--min-gain", type=float, default=72.0,
                        help="assignments a swap must win in the `gain` policy (see bench_ep.py --cache-min-gain)")
    args = parser.parse_args()

    trace = analysis.load_forward_trace(sorted(glob.glob(os.path.join(args.run_dir, "routing_rank*.npz"))))
    L, N, _ = trace.true.shape
    report = {"tokens": N, "layers": L, "sequences": trace.num_seqs, "seq_len": trace.seq_len}
    md = [f"# Routing analysis: {os.path.basename(os.path.normpath(args.run_dir))}", "",
          f"{N} tokens ({trace.num_seqs} sequences x {trace.seq_len}), {L} MoE layers, "
          f"{NUM_EXPERTS} experts, top-{TOP_K}.", ""]  # yapf: disable

    # ---- 1. predictability ----
    recall = analysis.recall_by_layer(trace, BUDGETS)
    report["recall"] = {name: np.nanmean(r, axis=0).tolist() for name, r in recall.items()}
    report["recall_by_layer"] = {name: r.tolist() for name, r in recall.items()}
    md += ["## 1. Per-token prediction", "",
           "Share of a token's true top-8 experts inside the predictor's top-P, mean over layers "
           "(chance is P/256).", ""]  # yapf: disable
    md += table(["predictor"] + [f"P={b}" for b in BUDGETS],
                [[name] + [float(v) if not np.isnan(v) else "-" for v in np.nanmean(r, axis=0)]
                 for name, r in recall.items()])
    thirds = [slice(0, L // 3), slice(L // 3, 2 * L // 3), slice(2 * L // 3, L)]
    md += ["Recall at P=8 by depth (first / middle / last third of the layers):", ""]
    md += table(["predictor", "early", "middle", "late"],
                [[name] + [float(np.nanmean(r[s, 0])) for s in thirds] for name, r in recall.items()])

    # ---- 2. popularity ----
    pop = analysis.popularity(trace)
    report["popularity"] = {"share_of_top": pop["share_of_top"], "max_over_mean": pop["max_over_mean"],
                            "domain_names": pop["domain_names"],
                            "domain_top32_overlap": pop["domain_top32_overlap"].tolist()}  # yapf: disable
    # Input of bench_ep.py --cache-popularity.
    np.save(os.path.join(args.run_dir, "expert_popularity.npy"), pop["counts"])
    md += ["## 2. Expert popularity", "",
           "Share of all assignments going to the n most used experts of a layer (mean over layers; "
           "uniform would be n/256):", ""]  # yapf: disable
    md += table([f"top {n}" for n in pop["share_of_top"]], [[float(v) for v in pop["share_of_top"].values()]])
    md += [f"Busiest expert gets {pop['max_over_mean']:.1f}x the mean load.", "",
           "Overlap of the 32 most used experts between domains (1 = same experts):", ""]  # yapf: disable
    md += table([""] + pop["domain_names"],
                [[a] + [float(v) for v in row] for a, row in zip(pop["domain_names"], pop["domain_top32_overlap"])])

    # ---- 3. EP simulation ----
    md += ["## 3. Simulated expert parallelism", "",
           "`remote`: share of assignments that leave their rank (what the all-to-all carries). "
           "`inter-node`: share that leave their node. `swaps`: experts loaded per rank per layer "
           "per step. `imbalance`: max/mean of assignments computed per rank. Policies are scored "
           "on the second half of the steps; `static` is fitted on the first half.", ""]  # yapf: disable
    report["simulation"] = []
    top_predictions = {name: pred[:, :, :TOP_K].copy() for name, pred in trace.pred.items()}
    # Layer 0 has no previous layer: fall back to the pre-attention prediction there.
    top_predictions["prev-layer"][0] = top_predictions["pre-attention"][0]
    for ranks in args.ranks:
        for sharding in ("iid", "domain"):
            for seqs in args.seqs_per_step:
                deal = analysis.deal_sequences(trace, ranks, seqs, sharding)
                if deal.shape[0] < 4:
                    continue
                true_counts = analysis.count_matrices(trace.true, deal, trace.seq_len)
                predicted = {name: analysis.count_matrices(pred, deal, trace.seq_len)
                             for name, pred in top_predictions.items()}  # yapf: disable
                rows = analysis.simulate_cache(true_counts, predicted, args.slots, args.tasks_per_node,
                                               min_gain=args.min_gain)
                setting = {"ranks": ranks, "nodes": ranks // args.tasks_per_node, "sharding": sharding,
                           "tokens_per_step": seqs * trace.seq_len, "steps": int(deal.shape[0])}  # yapf: disable
                report["simulation"].append({**setting, "rows": rows})
                md += [f"### {ranks} ranks on {setting['nodes']} node(s), {sharding} shards, "
                       f"{setting['tokens_per_step']} tokens per rank per step", ""]  # yapf: disable
                md += table(["cache slots", "policy", "remote", "inter-node", "swaps", "imbalance"],
                            [[r["slots"], r["policy"], float(r["remote"]), float(r["inter_node"]), r["swaps"],
                              r["imbalance"]] for r in rows])  # yapf: disable

    # ---- 4. placement ----
    md += ["## 4. Expert placement", ""]
    half = N // 2
    report["placement"] = []
    rows = []
    for ranks in args.ranks:
        contiguous = np.arange(NUM_EXPERTS) // (NUM_EXPERTS // ranks)
        fit_counts = np.stack([np.bincount(trace.true[l, :half].ravel(), minlength=NUM_EXPERTS) for l in range(L)])
        test_counts = np.stack([np.bincount(trace.true[l, half:].ravel(), minlength=NUM_EXPERTS) for l in range(L)])
        balanced = analysis.balanced_placement(fit_counts, ranks)

        def imbalance(home):  # max/mean of per-rank load, mean over layers
            load = np.stack([[test_counts[l][np.broadcast_to(home, (L, NUM_EXPERTS))[l] == r].sum()
                              for r in range(ranks)] for l in range(L)])
            return float((load.max(axis=1) / load.mean(axis=1)).mean())

        layers = range(0, L, 4)  # clustering every 4th layer is enough for the trend
        clustered = {l: analysis.coactivation_placement(trace.true[l, :half], ranks) for l in layers}
        spread = {
            "contiguous": np.mean([analysis.ranks_per_token(trace.true[l, half:], contiguous) for l in layers]),
            "balanced": np.mean([analysis.ranks_per_token(trace.true[l, half:], balanced[l]) for l in layers]),
            "co-activation": np.mean([analysis.ranks_per_token(trace.true[l, half:], clustered[l]) for l in layers]),
        }
        entry = {"ranks": ranks, "imbalance_contiguous": imbalance(contiguous), "imbalance_balanced": imbalance(balanced),
                 "ranks_per_token": {k: float(v) for k, v in spread.items()}}  # yapf: disable
        report["placement"].append(entry)
        rows.append([ranks, entry["imbalance_contiguous"], entry["imbalance_balanced"]] +
                    [float(v) for v in spread.values()])
    md += ["Load imbalance (max/mean assignments per rank, whole-trace totals) with AutoEP's contiguous "
           "placement and after a popularity-balancing shuffle, and the number of distinct ranks a "
           "token's 8 experts live on under three placements (fitted on the first half of the tokens, "
           "scored on the second):", ""]  # yapf: disable
    md += table(["ranks", "imbalance contiguous", "imbalance balanced", "ranks/token contiguous",
                 "ranks/token balanced", "ranks/token co-activation"], rows)  # yapf: disable

    with open(os.path.join(args.run_dir, "routing_analysis.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(args.run_dir, "routing_analysis.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
