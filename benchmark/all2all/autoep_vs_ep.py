"""Benchmark DeepSpeed's AutoEP MoE layer against its explicit ("regular") MoE layer.

One MoE layer with Qwen3.6-35B-A3B's shapes (256 experts, top-8, SwiGLU experts of
width 512 on 2048-wide tokens), the same expert weights in every mode, replaying
recorded routing. Every mode is timed from tokens to the layer's output: router,
dispatch, experts, combine.

Modes:
    MoE, no drop        deepspeed.moe.layer.MoE(k=8, drop_tokens=False), the explicit
                        layer API. Every expert's buffer is padded to the busiest
                        expert's token count on any rank, the all2all is even, and
                        the experts run one by one over the padded buffers. Nothing
                        is dropped, so it is the reference for the checks.
    MoE, capacity 1.0   The same layer as it is configured by default
                        (drop_tokens=True, eval_capacity_factor=1.0): buffers hold
                        the average count and tokens beyond it are dropped, so its
                        output differs. The share of dropped copies is printed.
    AutoEP comm         AutoEPMoELayer with the default all2all backend.
    AutoEP rbd          AutoEPMoELayer with comm_backend="rbd".
    AutoEP rbd pipe 2   The same with comm_rbd_pipeline_degree=2.
    standalone plain    AutoEP's router and experts around this repo's plain all2all
                        (benchmark.all2all.comm.plain_combine_dispatch, fused merge).
    standalone rbd      AutoEP's router and experts around spec_ep.rbd.

The layers route with their own gates, so the recorded routing goes in through the
gate weights (harness.gate_weight, harness.make_gated_tokens).

Usage:
    srun -N 2 --ntasks-per-node=4 \
        python -u -m benchmark.all2all.autoep_vs_ep \
        logs/2026_oct/2026-10-16_14-07-50 0 20 39 --scaling strong weak [--out results.json]
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F

import deepspeed
from deepspeed.module_inject.auto_ep_config import AutoEPConfig, MoELayerSpec
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
from deepspeed.moe.layer import MoE

from benchmark.all2all import harness
from benchmark.all2all.comm import plain_combine_dispatch
from spec_ep.rbd import RBD_combine_dispatch


class SwiGLU(torch.nn.Module):
    """One expert of the explicit MoE layer: down(silu(gate(x)) * up(x)), no biases."""

    def __init__(self, H: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(H, hidden, bias=False)
        self.up_proj = torch.nn.Linear(H, hidden, bias=False)
        self.down_proj = torch.nn.Linear(hidden, H, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the expert on rows of any leading shape.

        Returns:
            out: Rows of x's shape.
        """
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SourceMoE(torch.nn.Module):
    """A Hugging Face style MoE block for AutoEP to convert: a gate and fused experts.

    The weights depend only on the seed, so every rank builds the same block and
    AutoEP keeps each rank's own share of the experts.
    """

    def __init__(self, H: int, hidden: int, E: int, device: torch.device, seed: int) -> None:
        super().__init__()
        gen = torch.Generator(device=device).manual_seed(seed)
        randn = lambda *shape: torch.randn(*shape, generator=gen, device=device,
                                           dtype=torch.bfloat16) * shape[-1] ** -0.5
        self.gate = torch.nn.Linear(H, E, bias=False, device=device, dtype=torch.bfloat16)
        self.gate.weight.data.copy_(harness.gate_weight(E, H, device))
        self.experts = torch.nn.Module()
        self.experts.gate_up_proj = torch.nn.Parameter(randn(E, 2 * hidden, H))
        self.experts.down_proj = torch.nn.Parameter(randn(E, H, hidden))


def build_autoep_layer(
    source: SourceMoE,
    k: int,
    rank: int,
    world: int,
    **comm: object,
) -> AutoEPMoELayer:
    """Convert the source block into an AutoEP layer holding this rank's experts.

    Collective on first use of a backend: AutoEP creates its process groups.

    Args:
        source: The block to convert.
        k: Experts per token.
        rank: This rank.
        world: Number of ranks, the EP size.
        **comm: AutoEPConfig fields of the communication backend.

    Returns:
        layer: The layer in eval mode, on the source's device.
    """
    E, H = source.gate.weight.shape
    spec = MoELayerSpec(
        moe_module_name="model.layers.0.mlp", model_family="qwen3_5_moe", router_name="gate",
        experts_name="experts", expert_storage="fused_3d", expert_w1_name="gate_up_proj",
        expert_w2_name="down_proj", expert_w3_name=None, num_experts=E, top_k=k, hidden_size=H,
        ffn_hidden_size=source.experts.down_proj.shape[2], score_func="softmax",
        score_apply="post", route_norm=True, gate_bias=False, return_router_logits=False,
        router_logits_capture_target="none", router_logits_capture_index=None,
        router_logits_capture_layer_name=None, has_shared_experts=False, shared_experts_name="",
        shared_experts_gate_name="")
    config = AutoEPConfig(enabled=True, autoep_size=world, **comm)
    layer = AutoEPMoELayer(spec, source, ep_size=world, ep_rank=rank, config=config)
    layer.set_deepspeed_parallelism()
    return layer.to(source.gate.weight.device).eval()


def build_explicit_layer(
    autoep: AutoEPMoELayer,
    k: int,
    world: int,
    drop_tokens: bool,
) -> MoE:
    """Build the explicit MoE layer with the gate and experts of an AutoEP layer.

    Args:
        autoep: Layer whose gate weight and local experts to copy.
        k: Experts per token.
        world: Number of ranks, the EP size.
        drop_tokens: False pads every expert to the busiest one's count. True keeps
            the default capacity factor of 1.0 and drops what doesn't fit.

    Returns:
        moe: The layer in eval mode, on the AutoEP layer's device.
    """
    w1, w2, w3 = autoep.experts.w1, autoep.experts.w2, autoep.experts.w3
    E, H = autoep.router.gate.weight.shape
    moe = MoE(H, SwiGLU(H, w1.shape[1]), num_experts=E, ep_size=world, k=k,
              drop_tokens=drop_tokens)
    moe.set_deepspeed_parallelism()
    moe = moe.to(w1.device).eval()
    experts = moe.deepspeed_moe.experts.to(torch.bfloat16)
    with torch.no_grad():
        moe.deepspeed_moe.gate.wg.weight.copy_(autoep.router.gate.weight)
        for e, expert in enumerate(experts.deepspeed_experts):
            expert.gate_proj.weight.copy_(w1[e])
            expert.up_proj.weight.copy_(w3[e])
            expert.down_proj.weight.copy_(w2[e])
    return moe


def dropped_share(route: torch.Tensor, E: int) -> torch.Tensor:
    """Count the copies a capacity factor of 1.0 drops on this rank.

    Returns:
        counts: [2] copies over their expert's capacity, and all copies.
    """
    num_tokens, k = route.shape
    capacity = max(-(-num_tokens * k // E), 4)
    per_expert = route.flatten().bincount(minlength=E)
    return torch.stack([(per_expert - capacity).clamp(min=0).sum(), per_expert.sum()])


if __name__ == "__main__":
    parser = harness.parser(__doc__)
    parser.add_argument("--expert-hidden", type=int, default=512, help="Width inside an expert")
    args = parser.parse_args()
    E, H = args.num_experts, args.hidden

    run = harness.launch(args)
    deepspeed.init_distributed(dist_backend=dist.get_backend(), auto_mpi_discovery=False)
    G, L = run.gpus_per_node, E // run.world
    layers = None
    records = []

    for case in harness.cases(args, run):
        k = case.route.shape[1]
        tokens = harness.make_gated_tokens(case.route, H, E, run.device, seed=run.rank)
        batch = tokens.unsqueeze(0)
        if layers is None:
            source = SourceMoE(H, args.expert_hidden, E, run.device, seed=0)
            layers = {
                "AutoEP comm": build_autoep_layer(source, k, run.rank, run.world),
                "AutoEP rbd": build_autoep_layer(source, k, run.rank, run.world,
                                                 comm_backend="rbd"),
                "AutoEP rbd pipe 2": build_autoep_layer(source, k, run.rank, run.world,
                                                        comm_backend="rbd",
                                                        comm_rbd_pipeline_degree=2),
            }
            del source
            autoep = layers["AutoEP comm"]
            layers["MoE, no drop"] = build_explicit_layer(autoep, k, run.world, drop_tokens=False)
            layers["MoE, capacity 1.0"] = build_explicit_layer(autoep, k, run.world,
                                                               drop_tokens=True)

        route = autoep.router(tokens, None)[1]
        if not torch.equal(route.sort(dim=1).values, case.route.sort(dim=1).values):
            raise RuntimeError("The gate did not reproduce the recorded routing.")

        def run_experts(rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
            # Rows arrive by source, but the grouped GEMM needs them by expert.
            local_ids = expert_ids - run.rank * L
            order = local_ids.argsort(stable=True)
            # scatter_add_ rather than bincount, which syncs with the host to size its output.
            counts = torch.zeros(L, dtype=torch.int32, device=rows.device)
            counts.scatter_add_(0, local_ids, torch.ones_like(local_ids, dtype=torch.int32))
            sorted_outputs = autoep.experts(rows[order], counts)
            outputs = sorted_outputs.new_empty(sorted_outputs.shape)
            outputs[order] = sorted_outputs
            return outputs

        def standalone_plain(_: harness.Expert) -> torch.Tensor:
            weights, route, _ = autoep.router(tokens, None)
            return plain_combine_dispatch(tokens, weights, run_experts, route, E, fused_merge=True)

        def standalone_rbd(_: harness.Expert) -> torch.Tensor:
            weights, route, _ = autoep.router(tokens, None)
            return RBD_combine_dispatch(tokens, weights, run_experts, route, E, G, run.local_group)

        # The layers hold their own experts, so the harness's expert argument is unused.
        modes = {
            "MoE, no drop": lambda _: layers["MoE, no drop"](batch)[0][0],
            "MoE, capacity 1.0": lambda _: layers["MoE, capacity 1.0"](batch)[0][0],
            "AutoEP comm": lambda _: layers["AutoEP comm"](batch)[0],
            "AutoEP rbd": lambda _: layers["AutoEP rbd"](batch)[0],
            "AutoEP rbd pipe 2": lambda _: layers["AutoEP rbd pipe 2"](batch)[0],
            "standalone plain": standalone_plain,
            "standalone rbd": standalone_rbd,
        }
        results = harness.measure(modes, harness.identity, args, syncs=True)
        harness.print_modes(harness.title(case, run), results, run)

        dropped = dropped_share(case.route, E)
        busiest = case.route.flatten().bincount(minlength=E).max()
        dist.all_reduce(dropped)
        dist.all_reduce(busiest, op=dist.ReduceOp.MAX)
        share = (dropped[0] / dropped[1]).item()
        if run.rank == 0:
            print(f"  explicit MoE: no drop pads each of the {E} expert buffers to {busiest.item()} "
                  f"rows (the mean is {case.route.numel() / E:.0f}); capacity 1.0 drops "
                  f"{share:.1%} of the copies", flush=True)
        records.append(harness.record(case, run, results=results, dropped_share=share,
                                      padded_rows=busiest.item()))
        harness.save(args.out, records, run)

    harness.finish()
