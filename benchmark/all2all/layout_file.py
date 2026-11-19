"""The layouts file: candidate layouts of every case, built offline, with statistics.

benchmark.all2all.build_layouts writes it and benchmark.all2all.layouts times what
is in it. A layout (spec_ep.hot_experts.Layout) says which slot each rank's tokens
use for each expert, which covers placements, swaps and replicas alike; a placement
is a layout with no replicas. describe() computes the statistics stored with each
layout. Files written by the older build_placements (one slot vector per placement)
still load.

Usage:
    from benchmark.all2all import layout_file
    layout_file.save(path, E, world, gpus_per_node, cases)
    file = layout_file.load(path, world, gpus_per_node)
    layouts = layout_file.case_layouts(file, "strong 20", device)
"""
import torch

from spec_ep.hot_experts import Layout, layout_loads, layout_route, placement_layout
from spec_ep.placement import estimate_ms


def describe(
    route: torch.Tensor,
    source: torch.Tensor,
    layout: Layout,
    E: int,
    world: int,
    gpus_per_node: int,
) -> dict:
    """Traffic, balance and estimated cost of one layout.

    Args:
        route: [num_tokens, k] experts of every token.
        source: [num_tokens] rank each token starts on.
        layout: Layout to describe.
        E: Total number of experts.
        world: Ranks in the run.
        gpus_per_node: Ranks per node.

    Returns:
        stats: "pilots" (RBD inter-node rows, rail) and "plain_net_rows";
            "replica_slots_per_rank"; "experts_moved" (weights that sit on another
            rank than in the contiguous layout: two per swap, one per replica) and
            "experts_moved_nodes" (those on another node); "rank_rows" and
            "node_rows" (routed expert rows as max / mean, min / mean and mean); and
            the fitted model's "rail_model_ms" and "plain_model_ms".
    """
    L, G = E // world, gpus_per_node
    rbd = layout_loads(route, source, layout, G, rbd=True, pilot="rail")
    plain = layout_loads(route, source, layout, G, rbd=False)
    rows = torch.bincount(layout_route(route, source, layout).flatten() // layout.slots_per_rank,
                          minlength=world).float()
    ratio = lambda x: {"max": (x.max() / x.mean()).item(), "min": (x.min() / x.mean()).item(),
                       "mean": x.mean().item()}
    slot_rank = torch.arange(layout.owner.numel(), device=route.device) // layout.slots_per_rank
    held = layout.owner >= 0
    home_rank = layout.owner[held] // L
    return {
        "pilots": rbd.net_out.sum().item(),
        "plain_net_rows": plain.net_out.sum().item(),
        "replica_slots_per_rank": layout.slots_per_rank - L,
        "experts_moved": (slot_rank[held] != home_rank).sum().item(),
        "experts_moved_nodes": (slot_rank[held] // G != home_rank // G).sum().item(),
        "rank_rows": ratio(rows),
        "node_rows": ratio(rows.view(-1, G).sum(dim=1)),
        "rail_model_ms": estimate_ms(rbd, world // G, rbd=True).item(),
        "plain_model_ms": estimate_ms(plain, world // G, rbd=False).item(),
    }


def save(
    path: str,
    E: int,
    world: int,
    gpus_per_node: int,
    cases: dict[str, dict[str, tuple[Layout, dict]]],
) -> None:
    """Write every case's layouts and statistics.

    Args:
        path: Output .pt file.
        E: Total number of experts.
        world: Ranks the layouts are for.
        gpus_per_node: Ranks per node.
        cases: Case name ("<scaling> <layer>") -> layout name -> (layout, stats).
    """
    stored = {}
    for case, layouts in cases.items():
        stored[case] = {
            "names": list(layouts),
            "tables": [layout.table.cpu() for layout, _ in layouts.values()],
            "slots_per_rank": [layout.slots_per_rank for layout, _ in layouts.values()],
            "owners": [layout.owner.cpu() for layout, _ in layouts.values()],
            "stats": {name: stats for name, (_, stats) in layouts.items()},
        }
    torch.save({"E": E, "world": world, "gpus_per_node": gpus_per_node, "cases": stored}, path)


def load(path: str, world: int, gpus_per_node: int) -> dict:
    """Read a layouts file and check it was built for this run's shape.

    Args:
        path: File from save(), or from the older build_placements.
        world: Ranks of this run.
        gpus_per_node: Ranks per node of this run.

    Returns:
        file: The stored dict, for case_layouts(). file["E"] is its expert count.
    """
    file = torch.load(path)
    if (file["world"], file["gpus_per_node"]) != (world, gpus_per_node):
        raise RuntimeError(f"{path} was built for {file['world']} ranks, {file['gpus_per_node']} "
                           f"per node, not {world} and {gpus_per_node}.")
    return file


def case_layouts(
    file: dict,
    case: str,
    device: torch.device,
    only: list[str] | None = None,
) -> dict[str, tuple[Layout, dict]]:
    """Layouts of one case, with their statistics.

    Args:
        file: From load().
        case: Case name, "<scaling> <layer>".
        device: Device to put the layouts on.
        only: Layout names to keep. None keeps all.

    Returns:
        layouts: Name -> (layout, stats), in the file's order.
    """
    stored = file["cases"][case]
    layouts = {}
    for i, name in enumerate(stored["names"]):
        if only is not None and name not in only:
            continue
        if "tables" in stored:
            layout = Layout(stored["tables"][i].to(device), stored["slots_per_rank"][i],
                            stored["owners"][i].to(device))
        else:  # build_placements stored one slot vector per placement.
            layout = placement_layout(stored["slots"][i].to(device), file["world"])
        layouts[name] = (layout, stored["stats"][name])
    return layouts
