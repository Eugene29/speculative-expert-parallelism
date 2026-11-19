"""Benchmark spec_ep's RBD against X-MoE's own MoE layer and plain all2all.

X-MoE's side is its code end to end, with nothing stubbed, copied or patched here.
--xmoe-dir goes first on sys.path, so `deepspeed` in this process is X-MoE's
DeepSpeed fork, and its layer is built through its public constructor with the
arguments Megatron-DeepSpeed-X-MoE passes (megatron/model/transformer.py):
    moe = MoE(H, expert, num_experts=E, ep_size=world, k=k, drop_tokens=False,
              use_uneven_all2all=True, use_pft=True, use_rbd=True, rbd_mesh_size=G)
    moe.set_deepspeed_parallelism()
One call of moe(tokens) is what gets timed: X-MoE's gate (TopKGateRBD), its
rbd_metadata, RBDispatcher, Experts and RBCombiner, over the process groups its own
deepspeed.utils.groups creates.

X-MoE's layer routes with its own gate, so the recorded routing goes in through the
gate's weights instead of around it. The first E dims of every token hold its gate
logits (its combine weights at its recorded experts, -1 elsewhere) and the gate
weight is [I_E | 0], so X-MoE's top-k picks exactly the recorded experts. X-MoE
combines with the raw top-k logits, so those are the combine weights of every mode.
The other modes run the same router math first (gshard_gate, the ops of X-MoE's gate
up to its top-k and auxiliary loss) and then their own dispatch and combine, so every
mode is timed from tokens to combined output.

The experts are identity for timing. X-MoE's Experts module still splits the rows per
local expert and concatenates the outputs, which costs it one host sync and one copy
of the rows; that is part of its layer and is left in.

Checks, before timing, with experts that scale rows by (their rank + 1) / world:
every mode is compared with plain. X-MoE's Experts module can't tell the experts on
one rank apart when a rank holds more than one (it prints that this isn't
implemented), so the factor is per rank, not per expert. X-MoE's layer as published
fails this check (see xmoe_rbd_fixes.patch for why); its timing is still that of the
published code. To time a corrected X-MoE, apply the patch to a copy of the clone and
pass that copy as --xmoe-dir:
    git -C ../X-MoE worktree add --detach $SCRATCH/X-MoE-fixed
    git -C $SCRATCH/X-MoE-fixed apply $PWD/benchmark/all2all/xmoe_rbd_fixes.patch

Host syncs per call are counted with torch.cuda.set_sync_debug_mode.
With --scaling weak, every rank replays a whole recording.

Usage:
    srun -N 2 --ntasks-per-node=4 \
        python -u -m benchmark.all2all.xmoe_vs_rbd \
        logs/2026_oct/2026-10-16_14-07-50 0 20 39 [--xmoe-dir ../X-MoE]
"""
import os
import subprocess
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

from benchmark.all2all import harness
from benchmark.all2all.comm import plain_combine_dispatch
from spec_ep.rbd import RBD_combine_dispatch

DEFAULT_XMOE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "X-MoE")


class RankExpert(torch.nn.Module):
    """Identity expert, or a scale by one factor while outputs are being checked."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass rows through, scaled if a factor is set.

        Returns:
            out: x, times self.scale if it is set.
        """
        return x if self.scale is None else x * self.scale


def build_xmoe_layer(
    xmoe_dir: str,
    H: int,
    E: int,
    k: int,
    gpus_per_node: int,
    device: torch.device,
) -> torch.nn.Module:
    """Build X-MoE's RBD MoE layer from its DeepSpeed fork, as Megatron-X-MoE does.

    Collective: X-MoE creates its expert-parallel and node-local process groups.

    Args:
        xmoe_dir: Root of the X-MoE clone. Its deepspeed package must be the one
            imported, so nothing may have imported deepspeed before.
        H: Token width.
        E: Total number of experts.
        k: Experts per token.
        gpus_per_node: Ranks per node, X-MoE's rbd_mesh_size.
        device: This rank's GPU.

    Returns:
        moe: deepspeed.moe.layer.MoE in eval mode, with RankExpert experts and the
            gate weight [I_E | 0].
    """
    sys.path.insert(0, xmoe_dir)
    import deepspeed
    from deepspeed.moe.layer import MoE

    if not os.path.abspath(deepspeed.__file__).startswith(os.path.abspath(xmoe_dir) + os.sep):
        raise RuntimeError(f"deepspeed was imported from {deepspeed.__file__}, not {xmoe_dir}.")
    deepspeed.init_distributed(dist_backend=dist.get_backend())
    moe = MoE(H, RankExpert(), num_experts=E, ep_size=dist.get_world_size(), k=k,
              drop_tokens=False, use_uneven_all2all=True, use_pft=True, use_rbd=True,
              rbd_mesh_size=gpus_per_node)
    moe.set_deepspeed_parallelism()
    moe = moe.to(device).eval()
    with torch.no_grad():
        moe.deepspeed_moe.gate.wg.weight.copy_(harness.gate_weight(E, H, device))
    return moe


def gshard_gate(
    tokens: torch.Tensor,
    wg: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route tokens with the ops of X-MoE's gate, up to its top-k and auxiliary loss.

    The same math as TopKGateRBD.forward and topkgating_unbalanced in X-MoE's
    moe_rbd.py, so the modes that don't run X-MoE's layer pay the same router cost.

    Args:
        tokens: [num_tokens, H] tokens on this rank.
        wg: [E, H] gate weight.
        k: Experts per token.

    Returns:
        route: [num_tokens, k] experts each token is routed to.
        weights: [num_tokens, k] float32 combine weights, the top-k logits.
        l_aux: Load-balancing loss, unused.
    """
    logits = F.linear(tokens.float(), wg.float())
    E = logits.shape[1]
    weights, route = torch.topk(logits, k=k, dim=1)
    scores = F.softmax(logits, dim=1)
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, route, 1)
    l_aux = torch.mean(scores.mean(dim=0) * mask.float().mean(dim=0)) * E * E / k
    return route, weights, l_aux


def set_expert_scale(moe: torch.nn.Module, scale: float | None) -> None:
    """Make every local expert of X-MoE's layer scale rows by scale, or pass them on.

    Args:
        moe: From build_xmoe_layer().
        scale: Factor, or None for identity experts.
    """
    for expert in moe.deepspeed_moe.experts.deepspeed_experts:
        expert.scale = scale


def describe_clone(xmoe_dir: str) -> str:
    """Commit of the X-MoE clone and whether its MoE code differs from it.

    Returns:
        text: Short commit hash, plus the changed files under deepspeed/moe, if any.
    """
    git = lambda *args: subprocess.run(["git", "-C", xmoe_dir, *args], capture_output=True,
                                       text=True).stdout
    changed = git("status", "--porcelain", "--", "deepspeed/moe").splitlines()
    state = "as published" if not changed else "modified: " + ", ".join(c[3:] for c in changed)
    return f"{git('rev-parse', '--short', 'HEAD').strip()} ({state})"


if __name__ == "__main__":
    parser = harness.parser(__doc__)
    parser.add_argument("--xmoe-dir", default=DEFAULT_XMOE_DIR, help="Root of the X-MoE clone")
    args = parser.parse_args()
    E, H = args.num_experts, args.hidden

    run = harness.launch(args)
    G, L = run.gpus_per_node, E // run.world
    wg = harness.gate_weight(E, H, run.device)
    by_rank = lambda rows, ids: rows * ((ids // L + 1) / run.world).to(rows.dtype).unsqueeze(-1)
    moe = None
    records = []
    if run.rank == 0:
        print(f"X-MoE clone {args.xmoe_dir} at {describe_clone(args.xmoe_dir)}", flush=True)

    for case in harness.cases(args, run):
        k = case.route.shape[1]
        tokens = harness.make_gated_tokens(case.route, H, E, run.device, seed=run.rank)
        if moe is None:
            moe = build_xmoe_layer(args.xmoe_dir, H, E, k, G, run.device)
        route = gshard_gate(tokens, wg, k)[0]
        if not torch.equal(route.sort(dim=1).values, case.route.sort(dim=1).values):
            raise RuntimeError("The gate did not reproduce the recorded routing.")

        def plain(expert: harness.Expert) -> torch.Tensor:
            route, weights, _ = gshard_gate(tokens, wg, k)
            return plain_combine_dispatch(tokens, weights, expert, route, E)

        def spec_ep_rbd(expert: harness.Expert) -> torch.Tensor:
            route, weights, _ = gshard_gate(tokens, wg, k)
            return RBD_combine_dispatch(tokens, weights, expert, route, E, G, run.local_group)

        def xmoe_rbd(expert: harness.Expert) -> torch.Tensor:
            # X-MoE's layer holds its own experts; expert only says which they are.
            scale = None if expert is harness.identity else (run.rank + 1) / run.world
            set_expert_scale(moe, scale)
            return moe(tokens)[0]

        modes = {"plain": plain, "xmoe_rbd": xmoe_rbd, "spec_ep_rbd": spec_ep_rbd}
        results = harness.measure(modes, by_rank, args, syncs=True)
        harness.print_modes(harness.title(case, run), results, run)
        records.append(harness.record(case, run, results=results))
        harness.save(args.out, records, run)

    harness.finish()
