"""Benchmark RBD dispatch and combine against a plain all2all.

Both take the same tokens, routing and expert function: dispatch the tokens to
their experts' ranks, run the experts, and combine the weighted outputs back on the
source rank. The plain version sends one row per (token, expert) pair in a single
all2all each way. RBD (spec_ep.rbd) sends one row per (token, destination node)
between nodes and copies it to the other experts within the node.

Modes (benchmark.all2all.comm): plain, plain fused (plain with RBD's merge kernel,
which separates the gain of a faster merge from that of fewer inter-node rows) and
rbd with the pilot rule of --pilot. Each is checked against plain with an expert
that scales rows by its id, then timed with identity experts, so only communication
is measured. The inter-node rows of plain and RBD are printed with the times.

RBD needs experts on more than one node to bypass any inter-node traffic, so run on
at least two nodes.

Usage:
    srun -N 2 --ntasks-per-node=4 \
        python -u -m benchmark.all2all.rbd_vs_plain \
        logs/2026_oct/2026-10-16_14-07-50 0 [20 39] [--pilot rail]
"""
import torch
import torch.distributed as dist

from benchmark.all2all import comm, harness


def inter_node_rows(route: torch.Tensor, E: int, run: harness.Launch) -> tuple[int, int, int]:
    """Count the rows crossing between nodes on dispatch, over all ranks.

    Collective. Combine sends the same number back.

    Args:
        route: [num_tokens, k] expert ids of this rank's tokens.
        E: Total number of experts.
        run: From harness.launch().

    Returns:
        plain: Copies on another node than their token; plain sends each one.
        rbd: (token, other node) pairs; RBD sends one pilot for each.
        copies: All (token, expert) copies.
    """
    G = run.gpus_per_node
    num_nodes = run.world // G
    route_node = route // (E // run.world) // G
    remote = route_node != run.rank // G
    token = torch.arange(route.shape[0], device=route.device).unsqueeze(1).expand_as(route)
    pilots = (token * num_nodes + route_node)[remote].unique().numel()
    rows = torch.tensor([remote.sum().item(), pilots, route.numel()], device=route.device)
    dist.all_reduce(rows)
    return tuple(rows.tolist())


if __name__ == "__main__":
    parser = harness.parser(__doc__)
    parser.add_argument("--pilot", choices=comm.PILOTS, default="rail", help="RBD pilot rule")
    args = parser.parse_args()
    E = args.num_experts

    run = harness.launch(args)
    # An expert that scales by its id catches rows sent to the wrong expert. Every term
    # of a token's output has the same sign, so a relative error is well defined.
    by_id = lambda rows, ids: rows * ((ids + 1) / E).to(rows.dtype).unsqueeze(-1)
    records = []

    for case in harness.cases(args, run):
        modes = {name: comm.build(name, case.tokens, case.weights, case.route, E,
                                  run.gpus_per_node, run.local_group)
                 for name in ("plain", "plain fused", f"rbd {args.pilot}")}
        results = harness.measure(modes, by_id, args)
        plain_rows, rbd_rows, copies = inter_node_rows(case.route, E, run)
        harness.print_modes(harness.title(case, run), results, run)
        if run.rank == 0:
            print(f"  inter-node rows per direction: plain {plain_rows} "
                  f"({plain_rows / copies:.1%} of copies), rbd {rbd_rows} "
                  f"({plain_rows / max(rbd_rows, 1):.2f}x fewer)", flush=True)
        records.append(harness.record(case, run, results=results, plain_rows=plain_rows,
                                      rbd_rows=rbd_rows))
        harness.save(args.out, records, run)

    harness.finish()
