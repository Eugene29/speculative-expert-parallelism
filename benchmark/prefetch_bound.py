"""How many pilots prefetched experts can remove at best, on recorded routing. One process.

RBD sends one pilot per (token, other node its experts are on). Fetching experts ahead
of a layer can remove pilots in two ways, and this replays a recording to bound both:

    guests: every rank holds N experts of other nodes for one layer and discards them.
        A pilot goes only when all of its token's copies on that node are guests.
        `greedy` is an oracle choice from the layer's own routing, one guest at a time
        by pilot credit. `bound` is the optimum of the linear relaxation of the exact
        choice, which no choice of G * N guests per node can beat.
    swaps: two ranks exchange experts for good, so the placement drifts toward one
        with fewer pilots at no cost in memory. A swap changes the pilots of every
        node, so the search scores the pilots of all tokens. `swaps` is a descent by
        the best exact swap from the contiguous placement, and `partition` is
        Mt-KaHyPar's partition of the token hypergraph (a hyperedge per token over
        its experts and its node, connectivity objective, which is the pilot count)
        refined by the same descent. Both are fit to the very batch they are scored
        on, so they flatter what a placement learned from earlier batches would do.

Everything is a share of the pilots the contiguous placement sends with no guests.

Usage:
    python -m benchmark.prefetch_bound LOGS/model --nodes 4 --out LOGS/bound_4n.json
    python -m benchmark.prefetch_bound LOGS/model --nodes 2 --layers 0 10 20 --lp
    python -m benchmark.prefetch_bound LOGS/model --nodes 4 --held-out --cap 1.05
    python -m benchmark.prefetch_bound LOGS/model --nodes 4 --held-out --fit-on history
    python -m benchmark.prefetch_bound LOGS/model --nodes 4 --placements LOGS/placements.pt
    python -m benchmark.prefetch_bound LOGS/model --placements LOGS/static.pt --fit-on history
    python -m benchmark.prefetch_bound LOGS/model --placements LOGS/busiest.pt --norm 8 --caps 1.02
    PYTHONPATH=/pscratch/sd/e/eku/pylibs:. python -m benchmark.prefetch_bound LOGS/model --partition
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

G = 4
GUESTS = (1, 2, 3, 4, 8, 16)  # per rank


def load_routing(run_dir: Path, name: str) -> torch.Tensor:
    """Read a recording of every rank.

    Returns:
        routing: [layers, ranks, num_tokens, k] experts of every token.
    """
    files = sorted(run_dir.glob(f"{name}_rank*.pt"), key=lambda f: int(f.stem.split("rank")[1]))
    return torch.stack([torch.load(f).long() for f in files], dim=1)


def visits(route: torch.Tensor, node_of: torch.Tensor, nodes: int) -> torch.Tensor:
    """Count every token's copies on each node.

    Returns:
        cnt: [num_tokens, nodes] copies of the token whose expert is on that node.
    """
    cnt = torch.zeros(route.shape[0], nodes, dtype=torch.long, device=route.device)
    return cnt.scatter_add_(1, node_of[route], torch.ones_like(route))


def pilots(cnt: torch.Tensor, away: torch.Tensor) -> int:
    """Count the (token, other node) pairs with at least one copy."""
    return int(((cnt > 0) & away).sum())


class Swaps:
    """A placement of the experts on nodes, improved by exact swaps of two experts.

    Holds node_of [E], the copies of every token per node, and the tokens of every
    expert, so a swap is scored on the tokens it touches only.
    """

    def __init__(
        self,
        route: torch.Tensor,
        home: torch.Tensor,
        node_of: torch.Tensor,
        nodes: int,
        cap: float = float("inf"),
        norm: float = 1.0,
    ) -> None:
        """Index the routing.

        Args:
            route: [num_tokens, k] experts of every token of every rank.
            home: [num_tokens] node each token is on.
            node_of: [E] node of each expert to start from.
            nodes: Number of nodes.
            cap: Most copies a node's experts may get, as a multiple of the mean over
                the nodes. A swap may not push a node over it, or further over it.
            norm: The search lowers the sum over the nodes of (pilots the node
                receives) ** norm. 1 counts pilots. A large norm lowers what the
                busiest node receives, which is what an all2all waits for.
        """
        self.route, self.nodes, self.node_of = route, nodes, node_of.clone()
        self.load = torch.bincount(route.flatten(), minlength=node_of.numel()).float()
        self.cap = cap * self.load.sum() / nodes
        self.away = torch.arange(nodes, device=route.device) != home[:, None]  # [num_tokens, nodes]
        self.cnt = visits(route, node_of, nodes)
        order = route.flatten().argsort(stable=True)
        self.token = order // route.shape[1]
        ends = torch.bincount(route.flatten(), minlength=node_of.numel()).cumsum(0)
        self.span = torch.stack([torch.cat([ends[:1] * 0, ends[:-1]]), ends], dim=1).tolist()
        self.total = pilots(self.cnt, self.away)
        self.norm, self.received = norm, ((self.cnt > 0) & self.away).sum(dim=0).double()
        self.made: list[tuple[int, int]] = []  # the swaps, as pairs of experts, in order

    def _only(self, e: int, f: int) -> torch.Tensor:
        """Tokens routed to e and not to f."""
        rows = self.token[self.span[e][0] : self.span[e][1]]
        return rows[~torch.isin(rows, self.token[self.span[f][0] : self.span[f][1]])]

    def _moved(self, e: int, f: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The tokens a swap of e and f touches, and their copies per node after it."""
        a, b = int(self.node_of[e]), int(self.node_of[f])
        rows_e, rows_f = self._only(e, f), self._only(f, e)
        rows = torch.cat([rows_e, rows_f])
        cnt = self.cnt[rows]
        step = torch.ones(rows.numel(), dtype=torch.long, device=rows.device)
        step[rows_e.numel() :] = -1
        cnt[:, a] -= step
        cnt[:, b] += step
        return rows, cnt

    def candidates(self, count: int) -> list[tuple[int, int]]:
        """The swaps that look best when the tokens routed to both experts are ignored.

        Moving e off its node frees a pilot of every token whose only copy there it
        is; moving it onto node b opens one for every token with no copy there. Both
        are sums over e's tokens, so every pair is scored at once.

        Returns:
            pairs: `count` (e, f) with e and f on different nodes, most promising first.
        """
        k, E = self.route.shape[1], self.node_of.numel()
        at = self.node_of[self.route]
        only = (self.cnt.gather(1, at) == 1) & self.away.gather(1, at)
        flat = self.route.flatten()
        leave = torch.zeros(E, device=flat.device).index_add_(0, flat, only.flatten().float())
        opens = ((self.cnt == 0) & self.away).float().repeat_interleave(k, dim=0)
        enter = torch.zeros(E, self.nodes, device=flat.device).index_add_(0, flat, opens)
        one_way = enter[:, self.node_of] - leave[:, None]  # [e, f]: e moves to f's node
        delta = one_way + one_way.T
        delta[self.node_of[:, None] == self.node_of[None, :]] = float("inf")
        # e's node gets f's load for e's, and may not end over the cap or above both nodes' loads now.
        node_load = torch.zeros(self.nodes, device=flat.device).index_add_(0, self.node_of, self.load)
        mine = node_load[self.node_of]
        after = mine[:, None] - self.load[:, None] + self.load[None, :]
        allowed = torch.maximum(mine[:, None], mine[None, :]).clamp_min(self.cap)
        delta[(after > allowed) | (after.T > allowed)] = float("inf")
        delta.masked_fill_(torch.ones_like(delta).tril().bool(), float("inf"))
        top = delta.flatten().topk(count, largest=False).indices
        return [(int(i) // E, int(i) % E) for i in top]

    def step(self, tries: int = 8) -> bool:
        """Make the best of the `tries` most promising swaps, if it lowers the score.

        Returns:
            improved: Whether a swap was made.
        """
        best = (0, None)
        for e, f in self.candidates(tries if self.norm == 1 else 4 * tries):
            if self.node_of[e] == self.node_of[f]:  # fewer allowed swaps than tries
                continue
            rows, cnt = self._moved(e, f)
            away = self.away[rows]
            change = ((cnt > 0) & away).sum(dim=0) - ((self.cnt[rows] > 0) & away).sum(dim=0)
            delta = ((self.received + change) ** self.norm).sum() - (self.received**self.norm).sum()
            if delta < best[0]:
                best = (delta, (e, f, rows, cnt, change))
        if best[1] is None:
            return False
        e, f, rows, cnt, change = best[1]
        self.cnt[rows] = cnt
        self.node_of[[e, f]] = self.node_of[[f, e]]
        self.made.append((e, f))
        self.received += change
        self.total += int(change.sum())
        return True

    def descend(self) -> list[int]:
        """Swap until no tried swap removes a pilot.

        Returns:
            trail: Pilots after 0, 1, 2, ... swaps.
        """
        trail = [self.total]
        while self.step():
            trail.append(self.total)
        return trail


def partition(route: torch.Tensor, home: torch.Tensor, E: int, nodes: int, seed: int) -> torch.Tensor:
    """Place the experts with Mt-KaHyPar: E / nodes per node, fewest pilots it finds.

    Returns:
        node_of: [E] node of each expert.
    """
    import mtkahypar

    global _MTK
    if "_MTK" not in globals():
        _MTK = mtkahypar.initialize(16, False)
    mtkahypar.set_seed(seed)
    pins = torch.cat([route.sort(dim=1).values, E + home[:, None]], dim=1).cpu()
    edges, counts = pins.unique(dim=0, return_counts=True)
    context = _MTK.context_from_preset(mtkahypar.PresetType.QUALITY)
    context.set_partitioning_parameters(nodes, 0.0, mtkahypar.Objective.KM1)
    context.logging = False
    graph = _MTK.create_hypergraph(
        context, E + nodes, edges.shape[0], edges.tolist(), [1] * (E + nodes), counts.tolist()
    )
    graph.add_fixed_vertices([-1] * E + list(range(nodes)), nodes)
    done = graph.partition(context)
    return torch.tensor([done.block_id(v) for v in range(E)], device=route.device)


def guests_greedy(route: torch.Tensor, node_of: torch.Tensor, node: int, nodes: int, most: int) -> list[int]:
    """Take one node's guests one at a time by pilot credit, from its own tokens' routing.

    Args:
        route: [num_tokens, k] experts of the tokens on this node.
        most: Guests to take, for the whole node.

    Returns:
        left: Pilots this node sends with 0, 1, ..., most guests.
    """
    dest = node_of[route]
    taken = torch.zeros(node_of.numel(), dtype=torch.bool, device=route.device)
    same = dest.unsqueeze(2) == dest.unsqueeze(1)
    left = []
    for _ in range(most + 1):
        leaving = (dest != node) & ~taken[route]
        cnt = torch.zeros(route.shape[0], nodes, device=route.device).scatter_add_(1, dest, leaving.float())
        left.append(int((cnt > 0).sum()))
        together = (same & leaving.unsqueeze(1)).sum(dim=2).clamp_min(1)
        credit = torch.zeros(node_of.numel(), device=route.device)
        credit.scatter_add_(0, route.flatten(), (leaving / together).flatten())
        taken[credit.argmax()] = True
    return left


def guests_bound(route: torch.Tensor, node_of: torch.Tensor, node: int, counts: list[int]) -> list[float]:
    """Bound the pilots any choice of guests removes for one node, by a linear program.

    A pilot is the set of its token's experts on one other node, and goes when all of
    them are guests: maximize sum(w_s * y_s) with y_s <= x_e for every expert e of set
    s and sum(x) <= guests. Relaxing x and y to [0, 1] can only raise the optimum.

    Args:
        route: [num_tokens, k] experts of the tokens on this node.
        counts: Guests for the whole node, one program each.

    Returns:
        removed: The most pilots each count can remove.
    """
    E, dest = node_of.numel(), node_of[route]
    sets = []
    for other in set(node_of.tolist()) - {node}:
        on = torch.where(dest == other, route, -1).sort(dim=1, descending=True).values
        sets.append(on[on[:, 0] >= 0])
    sets, weight = torch.cat(sets).cpu().unique(dim=0, return_counts=True)
    member = (sets >= 0).nonzero()
    rows = np.arange(member.shape[0])
    lhs = coo_matrix(
        (np.r_[np.ones(rows.size), -np.ones(rows.size), np.ones(E)],
         (np.r_[rows, rows, np.full(E, rows.size)],
          np.r_[E + member[:, 0].numpy(), sets[member[:, 0], member[:, 1]].numpy(), np.arange(E)])),
        shape=(rows.size + 1, E + sets.shape[0]),
    ).tocsr()
    cost = np.r_[np.zeros(E), -weight.numpy().astype(float)]
    removed = []
    for count in counts:
        rhs = np.r_[np.zeros(rows.size), count]
        removed.append(-linprog(cost, A_ub=lhs, b_ub=rhs, bounds=(0, 1), method="highs").fun)
    return removed


def layer_bounds(
    route: torch.Tensor,
    home: torch.Tensor,
    E: int,
    nodes: int,
    lp: bool,
    seeds: int,
) -> dict[str, object]:
    """Everything this file measures for one layer.

    Returns:
        row: Pilots under the contiguous placement and under each remedy.
    """
    contiguous = torch.arange(E, device=route.device) // (E // nodes)
    search = Swaps(route, home, contiguous, nodes)
    trail = search.descend()
    row = {"none": trail[0], "swaps": trail[-1], "swap_trail": trail}
    best = search.node_of
    for seed in range(seeds):
        refined = Swaps(route, home, partition(route, home, E, nodes, seed), nodes)
        first = refined.total
        refined.descend()
        row.setdefault("partition_raw", []).append(first)
        row.setdefault("partition", []).append(refined.total)
        if refined.total <= min(row["partition"] + [row["swaps"]]):
            best = refined.node_of
    row["best"] = min(row.get("partition", []) + [row["swaps"]])

    for name, node_of in (("guests", contiguous), ("guests_on_best", best)):
        left = [guests_greedy(route[home == n], node_of, n, nodes, G * GUESTS[-1]) for n in range(nodes)]
        row[name] = {N: sum(node[G * N] for node in left) for N in GUESTS}
    if lp:
        removed = [guests_bound(route[home == n], contiguous, n, [G * N for N in GUESTS]) for n in range(nodes)]
        row["guests_bound"] = {N: row["none"] - sum(node[i] for node in removed) for i, N in enumerate(GUESTS)}
    return row


def held_out(
    fit: tuple[torch.Tensor, torch.Tensor],
    scored: tuple[torch.Tensor, torch.Tensor],
    E: int,
    nodes: int,
    seeds: int,
    cap: float,
) -> dict[str, float]:
    """Fit a placement to one set of tokens and score it on another.

    Args:
        fit: The [num_tokens, k] routing and [num_tokens] nodes the placement is fit to.
        scored: The same for the tokens it is scored on.

    Returns:
        row: Shares of the contiguous placement's value.
            fit: pilots on the tokens the placement was fit to.
            scored: pilots on the scored tokens.
            any node: nodes a scored token's experts are on, which is what it would
                send from a node chosen at random. It leaves out what the placement
                learned about which node a token is on.
            load: copies the busiest node's experts get from the scored tokens, as a
                multiple of the mean.
            receiver: pilots the busiest node receives from the scored tokens, as a
                share of what the busiest node receives under the contiguous
                placement. An all2all is as slow as its busiest link.
    """
    route, home = scored
    contiguous = torch.arange(E, device=route.device) // (E // nodes)
    search = Swaps(*fit, contiguous, nodes, cap)
    before = search.total
    search.descend()
    best, best_total = search.node_of, search.total
    for seed in range(seeds):
        refined = Swaps(*fit, partition(*fit, E, nodes, seed), nodes, cap)
        refined.descend()
        if refined.total < best_total:
            best, best_total = refined.node_of, refined.total

    away = torch.arange(nodes, device=route.device) != home[:, None]
    cnt, cnt0 = visits(route, best, nodes), visits(route, contiguous, nodes)
    received, received0 = ((cnt > 0) & away).sum(dim=0).float(), ((cnt0 > 0) & away).sum(dim=0).float()
    load = cnt.sum(dim=0).float()
    return {
        "fit": best_total / before,
        "scored": pilots(cnt, away) / pilots(cnt0, away),
        "any node": int((cnt > 0).sum()) / int((cnt0 > 0).sum()),
        "load": (load.max() / load.mean()).item(),
        "receiver": (received.max() / received0.max()).item(),
    }


def deal(node_of: torch.Tensor, load: torch.Tensor, nodes: int) -> torch.Tensor:
    """Give every node's experts to its ranks, dealt by load so the ranks get equal shares.

    Returns:
        rank_of: [E] rank of each expert.
    """
    E = node_of.numel()
    L = E // (nodes * G)
    rank_of = torch.empty_like(node_of)
    snake = torch.cat([torch.arange(G), torch.arange(G).flip(0)]).repeat(L)[: G * L].to(node_of.device)
    for n in range(nodes):
        experts = (node_of == n).nonzero().flatten()
        experts = experts[load[experts].argsort(descending=True, stable=True)]
        rank_of[experts] = n * G + snake
    return rank_of


def schedule(made: list[tuple[int, int]], rank_of: torch.Tensor, L: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a search's swaps into exchanges of two seats, then bring every expert to its rank.

    A seat is a rank's place for one expert, rank * L + place, and every expert starts
    in the seat of its own id. The search's swaps come first, in order, so the pilots
    fall with every one. Swaps inside a node follow, until every expert is on the rank
    that rank_of gives it. A swap never exchanges two seats of one rank.

    Returns:
        pairs: [num_swaps, 2] the two seats of every swap, in order.
        seat: [E] seat of each expert after all of them.
    """
    seat = list(range(rank_of.numel()))
    pairs = []

    def swap(e: int, f: int) -> None:
        if seat[e] // L != seat[f] // L:
            pairs.append((seat[e], seat[f]))
        seat[e], seat[f] = seat[f], seat[e]

    for e, f in made:
        swap(e, f)
    target = rank_of.tolist()
    wrong = [e for e in range(len(seat)) if seat[e] // L != target[e]]
    while wrong:
        e = wrong.pop()
        if seat[e] // L == target[e]:
            continue
        # An expert on e's rank-to-be that has to leave it; best one that wants e's rank.
        there = [f for f in wrong if seat[f] // L == target[e]]
        f = next((f for f in there if target[f] == seat[e] // L), there[0])
        swap(e, f)
    return torch.tensor(pairs).view(-1, 2), torch.tensor(seat)


def place_layer(
    route: torch.Tensor,
    home: torch.Tensor,
    E: int,
    nodes: int,
    caps: list[float],
    norm: float = 1.0,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Fit one layer's placement per load cap to its routing.

    Returns:
        fits: Per placement, "seat" [E], the seat of every expert, and "pairs"
            [num_swaps, 2], the swaps of two seats that lead there from the
            contiguous placement. "ranks" keeps the experts on their nodes and only
            deals them to the ranks by load, which separates that effect from the
            swaps'.
        totals: Per placement, and for the contiguous one: the pilots, what the
            busiest node receives, and what the busiest rank's experts get.
    """
    torch.set_num_threads(4)
    L = E // (nodes * G)
    contiguous = torch.arange(E, device=route.device) // (E // nodes)
    elsewhere = torch.arange(nodes, device=route.device) != home[:, None]
    load = torch.bincount(route.flatten(), minlength=E).float()
    searches = {"ranks": Swaps(route, home, contiguous, nodes)}
    for cap in caps:
        searches[f"swaps{cap:g}"] = Swaps(route, home, contiguous, nodes, cap, norm)
        searches[f"swaps{cap:g}"].descend()

    fits = {}
    totals = {"contiguous": (contiguous, torch.arange(E))}
    for name, search in searches.items():
        pairs, seat = schedule(search.made, deal(search.node_of, load, nodes).cpu(), L)
        fits[name] = {"seat": seat, "pairs": pairs}
        totals[name] = (search.node_of, seat)
    for name, (node_of, seat) in totals.items():
        received = ((visits(route, node_of, nodes) > 0) & elsewhere).sum(dim=0)
        rank_load = torch.zeros(nodes * G).index_add_(0, seat // L, load.cpu())
        totals[name] = torch.tensor([received.sum(), received.max(), rank_load.max(), 0]).float()
        totals[name][3] = len(fits[name]["pairs"]) if name in fits else 0
    return fits, totals


def placements(
    routing: torch.Tensor,
    home: torch.Tensor,
    E: int,
    nodes: int,
    caps: list[float],
    norm: float = 1.0,
) -> dict[str, dict[str, object]]:
    """Fit a placement per layer and load cap to a whole recording, for the model scripts.

    Prints, per placement and over all layers: the pilots, what the busiest node
    receives and what the busiest rank's experts get, each as a share of the
    contiguous placement's, and the swaps it takes per layer. On the CPU the layers
    are fit by 8 processes.

    Returns:
        fits: Per placement, "seat" [layers, E] for scripts/ds_placed.py and "pairs",
            a [num_swaps, 2] tensor per layer, for scripts/ds_swaps.py.
    """
    jobs = [(route.flatten(0, 1).to(home.device), home, E, nodes, caps, norm) for route in routing]
    if home.is_cuda:
        layers = [place_layer(*job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(8) as pool:
            layers = pool.starmap(place_layer, jobs)
    print("| placement | pilots | busiest node receives | busiest rank's load | swaps per layer |")
    print("|---|---|---|---|---|")
    base = sum(totals["contiguous"] for _, totals in layers)
    for name in layers[0][1]:
        total = sum(totals[name] for _, totals in layers)
        print(f"| {name} | " + " | ".join(f"{x:.1%}" for x in total[:3] / base[:3])
              + f" | {total[3] / len(layers):.0f} |")
    return {
        name: {"seat": torch.stack([fits[name]["seat"] for fits, _ in layers]),
               "pairs": [fits[name]["pairs"] for fits, _ in layers]}
        for name in layers[0][0]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, help="Directory with experts_rank{r}.pt")
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--experts", type=int, default=512, help="E, total experts")
    parser.add_argument("--layers", type=int, nargs="*", help="Layers to replay. Default: all")
    parser.add_argument("--lp", action="store_true", help="Also solve the guests' linear bound")
    parser.add_argument("--partition", type=int, default=0, metavar="SEEDS", help="Mt-KaHyPar runs per layer")
    parser.add_argument("--held-out", action="store_true",
                        help="Fit placements on half of every node's ranks and score them on the rest")
    parser.add_argument("--fit-on", metavar="NAME",
                        help="Fit on the recording NAME_rank{r}.pt of run_dir, such as history. "
                             "--held-out then scores on every rank of experts_rank{r}.pt")
    parser.add_argument("--placements", type=Path, metavar="FILE",
                        help="Fit a placement per layer and --caps entry and save their seats")
    parser.add_argument("--caps", type=float, nargs="+", default=[float("inf"), 1.2, 1.05])
    parser.add_argument("--norm", type=float, default=1.0,
                        help="With --placements: lower sum(pilots a node receives ** norm). "
                             "1 counts pilots, a large norm targets the busiest node")
    parser.add_argument("--cap", type=float, default=float("inf"),
                        help="Most load a node may get in a held-out fit, as a multiple of the mean")
    parser.add_argument("--device", help="cuda or cpu. A busy shared GPU is slower than the CPU here")
    parser.add_argument("--out", type=Path, help="Write every layer's row as JSON")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8)  # the default, every core, is far slower on these small tensors
    routing = load_routing(args.run_dir, "experts")
    ranks, T = routing.shape[1:3]
    home = (torch.arange(ranks * T) // T * args.nodes // ranks).to(device)
    print(f"{args.nodes} nodes, {ranks} ranks, {args.experts} experts, {T} tokens per rank, "
          f"top {routing.shape[3]}, {routing.shape[0]} layers recorded\n")
    layers = args.layers if args.layers else list(range(routing.shape[0]))
    if args.placements:
        fit_to = load_routing(args.run_dir, args.fit_on) if args.fit_on else routing
        fits = placements(fit_to, home, args.experts, args.nodes, args.caps, args.norm)
        torch.save(fits, args.placements)
        raise SystemExit
    if args.held_out:
        # Fit on --fit-on's recording, or on half of every node's ranks of this one.
        rank = (torch.arange(ranks * T) // T).to(device)
        half = rank % G < G // 2
        other = load_routing(args.run_dir, args.fit_on) if args.fit_on else None
        print("| layer | fit | scored | any node | load | receiver |\n|---|---|---|---|---|---|")
        rows = {}
        for i in layers:
            route = routing[i].flatten(0, 1).to(device)
            fit = (other[i].flatten(0, 1).to(device), home) if args.fit_on else (route[half], home[half])
            scored = (route, home) if args.fit_on else (route[~half], home[~half])
            row = rows[i] = held_out(fit, scored, args.experts, args.nodes, args.partition, args.cap)
            print(f"| {i} | {row['fit']:.1%} | {row['scored']:.1%} | {row['any node']:.1%} | "
                  f"{row['load']:.3f}x | {row['receiver']:.1%} |", flush=True)
            if args.out:
                args.out.write_text(json.dumps(rows))
        mean = {key: sum(row[key] for row in rows.values()) / len(rows) for key in rows[layers[0]]}
        print(f"| mean | {mean['fit']:.1%} | {mean['scored']:.1%} | {mean['any node']:.1%} | "
              f"{mean['load']:.3f}x | {mean['receiver']:.1%} |")
        raise SystemExit

    names = ["swaps"] + ["partition"] * bool(args.partition) + [f"guests {N}" for N in GUESTS]
    names += [f"bound {N}" for N in GUESTS] * args.lp + [f"best+guests {N}" for N in GUESTS]
    print("| layer | pilots per token | swaps made | " + " | ".join(names) + " |")
    print("|" + "---|" * (len(names) + 3))

    rows = {}
    for i in layers:
        row = rows[i] = layer_bounds(
            routing[i].flatten(0, 1).to(device), home, args.experts, args.nodes, args.lp, args.partition
        )
        cells = [row["swaps"]] + ([min(row["partition"])] if args.partition else [])
        cells += list(row["guests"].values()) + list(row.get("guests_bound", {}).values())
        cells += list(row["guests_on_best"].values())
        print(f"| {i} | {row['none'] / home.numel():.3f} | {len(row['swap_trail']) - 1} | "
              + " | ".join(f"{c / row['none']:.1%}" for c in cells) + " |", flush=True)
        if args.out:
            args.out.write_text(json.dumps(rows))
