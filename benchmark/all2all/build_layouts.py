"""Build candidate layouts offline, for benchmark.all2all.layouts.

Runs on one GPU (the login node's is enough), so no node time goes to searching.
For each scaling and recorded layer it rebuilds the routing every rank of a
WORLD-rank run would replay (benchmark.all2all.harness.replayed_routing) and builds
the layouts of the chosen families, all oracle, timing each on the wall clock:
    contiguous (always): expert e in slot e.
    partition:   even (spec_ep.placement.even_placement) and partition
                 (partition_placement, Kernighan-Lin).
    hypergraph:  mtk (hypergraph_placement, Mt-KaHyPar, fewest pilots of several
                 runs over presets and seeds), mtk+kl (refined with kl_refine),
                 kahypar and kahypar+bal (kahypar_placement without and with a node
                 load cap, fewest pilots of 3 seeds).
    greedy:      greedy <rule> (greedy_placement for the cost model of plain, or of
                 RBD with pilot rule first, rail, most or even), and with hypergraph
                 also greedy+mtk <rule>, the same search started from mtk+kl.
    swaps:       swap pilots S and swap copies S (spec_ep.hot_experts.hot_swaps with
                 a budget of S swaps), and swap model S (greedy_placement for rail
                 RBD from contiguous with at most S swaps).
    replicas:    dup node R and dup rank R (spec_ep.hot_experts.replica_layout, the
                 R most popular experts copied to every node or rank),
                 dup node-demand R and dup rank-demand R (each node or rank choosing
                 by its own tokens), and swap+dup (swap pilots 16, then
                 dup node-demand 32).
Each layout is stored with its build seconds, what its builder reports (accepted
swaps, repair moves, the kept run) and benchmark.all2all.layout_file.describe's
statistics. The file is rewritten after every case.

The hypergraph family needs Mt-KaHyPar and KaHyPar on the path:
    PYTHONPATH=/pscratch/sd/e/eku/pylibs:/pscratch/sd/e/eku/pylibs/kahypar_only
    KAHYPAR_INI=/pscratch/sd/e/eku/pylibs/kahypar_config/km1_kKaHyPar_sea20.ini

Usage:
    python -u -m benchmark.all2all.build_layouts \
        logs/2026_oct/2026-10-16_14-07-50 0 20 39 --world 16 --scaling strong weak \
        --families partition swaps replicas \
        --out /pscratch/sd/e/eku/hot_experts/4n/layouts.pt
"""
import argparse
import time
from collections.abc import Callable
from typing import NamedTuple

import torch

from benchmark.all2all import layout_file
from benchmark.all2all.harness import replayed_routing
from spec_ep.hot_experts import Layout, hot_swaps, placement_layout, replica_layout
from spec_ep.placement import (even_placement, greedy_placement, hypergraph_placement,
                               kahypar_placement, kl_refine, partition_placement, rank_loads)

FAMILIES = ["partition", "hypergraph", "greedy", "swaps", "replicas"]
# Cost models greedy_placement can search for: name -> (rbd, pilot).
GREEDY_RULES = {"plain": (False, "rail"), "first": (True, "first"), "rail": (True, "rail"),
                "most": (True, "most"), "even": (True, "even")}

# What a family returns: layout name -> (its slots or Layout, what its builder reports).
Built = dict[str, tuple[torch.Tensor | Layout, dict]]


class Routing(NamedTuple):
    """Routing of a whole run, and the run's shape.

    Attributes:
        route: [num_tokens, k] experts of every token.
        source: [num_tokens] rank each token starts on.
        E: Total number of experts.
        world: Ranks in the run.
        G: Ranks per node.
    """

    route: torch.Tensor
    source: torch.Tensor
    E: int
    world: int
    G: int


def timed(fn: Callable[[], object]) -> tuple[object, float]:
    """Run fn and time it on the wall clock, with the GPU synchronized.

    Returns:
        result: What fn returned.
        seconds: Wall time of fn.
    """
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def build_partition(r: Routing) -> Built:
    """Balance-only and Kernighan-Lin placements.

    Returns:
        built: even and partition.
    """
    even, even_s = timed(lambda: even_placement(r.route, r.E, r.world))
    partition, partition_s = timed(lambda: partition_placement(*r))
    return {"even": (even, {"seconds": even_s}), "partition": (partition, {"seconds": partition_s})}


def build_hypergraph(r: Routing, mtk_seeds: int, kahypar_seeds: int = 3) -> Built:
    """Mt-KaHyPar and KaHyPar partitions, each the fewest pilots of several runs.

    Args:
        r: Routing of the run.
        mtk_seeds: Mt-KaHyPar seeds per preset (QUALITY and HIGHEST_QUALITY).
        kahypar_seeds: KaHyPar seeds per variant.

    Returns:
        built: mtk, mtk+kl, kahypar and kahypar+bal. Each info holds the total
            seconds, the kept run and every run's seconds, repairs and pilots.
    """
    L = r.E // r.world
    pilots = lambda slots: rank_loads(r.route, r.source, slots[None], L, r.G).net_out.sum().item()

    def best_of(run: Callable[..., tuple], labels: list[dict], fields: list[str]) -> tuple:
        """Call run once per label and keep the placement with the fewest pilots."""
        runs = []
        for label in labels:
            (slots, *counts), seconds = timed(lambda: run(**label))
            runs.append({**label, "seconds": seconds, **dict(zip(fields, counts)),
                         "pilots": pilots(slots), "slots": slots})
        best = min(runs, key=lambda x: x["pilots"])
        strip = lambda x: {k: v for k, v in x.items() if k != "slots"}
        return best["slots"], {"seconds": sum(x["seconds"] for x in runs), "best_run": strip(best),
                               "runs": [strip(x) for x in runs]}

    built = {}
    built["mtk"] = best_of(
        lambda preset, seed: hypergraph_placement(*r, "load", preset=preset, seed=seed),
        [{"preset": p, "seed": s} for p in ("QUALITY", "HIGHEST_QUALITY") for s in range(mtk_seeds)],
        ["moves", "swaps"])
    refined, seconds = timed(lambda: kl_refine(r.route, r.source, built["mtk"][0], L, r.G))
    built["mtk+kl"] = (refined, {"seconds": built["mtk"][1]["seconds"] + seconds,
                                 "kl_seconds": seconds})
    for name, balance in (("kahypar", False), ("kahypar+bal", True)):
        built[name] = best_of(
            lambda seed: kahypar_placement(*r, balance=balance, seed=seed),
            [{"seed": s} for s in range(kahypar_seeds)], ["moves", "swaps", "refine_swaps"])
    return built


def build_greedy(r: Routing, start: torch.Tensor | None) -> Built:
    """Cost-model swap searches, one per rule.

    Args:
        r: Routing of the run.
        start: [E] mtk+kl's slots to also search from, or None.

    Returns:
        built: greedy <rule>, and greedy+mtk <rule> if start is given. Each info
            holds the accepted swaps and the model's estimate before and after.
    """
    built = {}
    for rule, (rbd, pilot) in GREEDY_RULES.items():
        starts = [(f"greedy {rule}", None)] + [(f"greedy+mtk {rule}", start)] * (start is not None)
        for name, begin in starts:
            (slots, history), seconds = timed(
                lambda: greedy_placement(*r, rbd=rbd, pilot=pilot, start=begin))
            built[name] = (slots, {"seconds": seconds, "greedy_swaps": len(history) - 1,
                                   "model_start_ms": history[0], "model_end_ms": min(history)})
    return built


def build_swaps(r: Routing, budgets: list[int]) -> Built:
    """A few swaps from the contiguous placement, for each objective and budget.

    Args:
        r: Routing of the run.
        budgets: Swap budgets S.

    Returns:
        built: swap pilots S, swap copies S and swap model S. Each info holds the
            swaps made.
    """
    built = {}
    for objective in ("pilots", "copies"):
        for S in budgets:
            (slots, swaps), seconds = timed(lambda: hot_swaps(*r, S, objective))
            built[f"swap {objective} {S}"] = (slots, {"seconds": seconds, "swaps": len(swaps)})
    for S in budgets:
        (slots, history), seconds = timed(
            lambda: greedy_placement(*r, max_swaps=S, warm_start=False))
        built[f"swap model {S}"] = (slots, {"seconds": seconds, "swaps": len(history) - 1})
    return built


def build_replicas(r: Routing, node_replicas: list[int], rank_replicas: list[int]) -> Built:
    """Hot experts copied to every node or rank, by overall popularity or by demand.

    Args:
        r: Routing of the run.
        node_replicas: Replicas per node, R, to try.
        rank_replicas: Replicas per rank, R, to try.

    Returns:
        built: dup node R, dup node-demand R, dup rank R, dup rank-demand R and
            swap+dup.
    """
    built = {}
    for scope, counts in (("node", node_replicas), ("rank", rank_replicas)):
        for R in counts:
            for choose, tag in (("global", ""), ("demand", "-demand")):
                layout, seconds = timed(lambda: replica_layout(*r, R, scope, choose))
                built[f"dup {scope}{tag} {R}"] = (layout, {"seconds": seconds})
    layout, seconds = timed(lambda: replica_layout(*r, 32, choose="demand",
                                                   slots=hot_swaps(*r, 16)[0]))
    built["swap+dup"] = (layout, {"seconds": seconds})
    return built


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", help="Directory holding experts_rank{r}.pt")
    parser.add_argument("layers", type=int, nargs="+", help="Layers whose routing to replay")
    parser.add_argument("--world", type=int, default=16, help="Ranks of the timed run")
    parser.add_argument("--scaling", nargs="+", choices=["strong", "weak"],
                        default=["strong", "weak"])
    parser.add_argument("--num-experts", type=int, default=256, help="E, total experts")
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--families", nargs="+", choices=FAMILIES,
                        default=["partition", "swaps", "replicas"])
    parser.add_argument("--swaps", type=int, nargs="*", default=[4, 16, 32, 64])
    parser.add_argument("--node-replicas", type=int, nargs="*", default=[16, 32, 64, 128, 192])
    parser.add_argument("--rank-replicas", type=int, nargs="*", default=[8, 16, 32])
    parser.add_argument("--mtk-seeds", type=int, default=3, help="Mt-KaHyPar seeds per preset")
    parser.add_argument("--out", required=True, help="Output .pt file")
    args = parser.parse_args()
    E, G, W = args.num_experts, args.gpus_per_node, args.world
    device = torch.device("cuda")
    routing = lambda scaling, layer: Routing(
        *replayed_routing(args.run_dir, layer, W, E, scaling, device), E, W, G)

    if "hypergraph" in args.families:
        # Mt-KaHyPar's first call in a process starts its thread pool; keep that out of timings.
        hypergraph_placement(*routing(args.scaling[0], args.layers[0]))

    cases = {}
    for scaling in args.scaling:
        for layer in args.layers:
            r = routing(scaling, layer)
            built: Built = {"contiguous": (torch.arange(E, device=device), {"seconds": 0.0})}
            if "partition" in args.families:
                built |= build_partition(r)
            if "hypergraph" in args.families:
                built |= build_hypergraph(r, args.mtk_seeds)
            if "greedy" in args.families:
                built |= build_greedy(r, built["mtk+kl"][0] if "mtk+kl" in built else None)
            if "swaps" in args.families:
                built |= build_swaps(r, args.swaps)
            if "replicas" in args.families:
                built |= build_replicas(r, args.node_replicas, args.rank_replicas)

            layouts = {}
            for name, (made, info) in built.items():
                layout = made if isinstance(made, Layout) else placement_layout(made, W)
                layouts[name] = (layout, {**info, **layout_file.describe(*r[:2], layout, E, W, G)})
            cases[f"{scaling} {layer}"] = layouts
            layout_file.save(args.out, E, W, G, cases)

            base = layouts["contiguous"][1]
            print(f"\n=== {scaling} layer {layer}, {r.route.shape[0] // W} tokens/rank", flush=True)
            for name, (_, s) in layouts.items():
                print(f"  {name:>20}: {s['seconds']:6.2f} s, moved {s['experts_moved']:4d} "
                      f"({s['experts_moved_nodes']:4d} across nodes), "
                      f"+{s['replica_slots_per_rank']:2d} slots/rank, pilots {s['pilots']:6d} "
                      f"({s['pilots'] / base['pilots']:.2f}x), plain rows {s['plain_net_rows']:6d} "
                      f"({s['plain_net_rows'] / base['plain_net_rows']:.2f}x), rank rows max/mean "
                      f"{s['rank_rows']['max']:.3f}, model ms rail {s['rail_model_ms']:.2f} "
                      f"plain {s['plain_model_ms']:.2f}", flush=True)
