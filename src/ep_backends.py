"""Swap the token exchange inside AutoEP's MoE layers for an external library.

"comm" keeps AutoEP's own all-to-all path. Any other name loads src/ep_<name>.py, whose
make_route(layers) returns route(layer, x, ro) -> [T, H]. The route replaces only
dispatch -> experts -> combine: AutoEP's router, grouped-GEMM experts and shared-expert
tail stay, so profiles of different backends differ only in how tokens move.
"""

import importlib
import types

import torch
from torch.profiler import record_function
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer, RouterOutput

from utils import print0


def _routed_forward(self, hidden_states):
    """AutoEP's forward with the exchange handed to self._ep_route (mirrors its DeepEP branch)."""
    bsz, seqlen, hdim = hidden_states.shape
    x = hidden_states.reshape(-1, hdim)

    with record_function("autoep/router"):
        ro = RouterOutput(*self.router(x, self.expert_bias))

    with torch.no_grad():
        self.tokens_per_expert.add_(ro.num_tokens_per_expert)

    output = self._ep_route(self, x, ro).reshape(bsz, seqlen, hdim)
    return self._finalize_output(output, x, hidden_states, hdim)


def _with_layer_range(forward):
    """Mark the whole MoE layer so every backend has one comparable total in the trace."""
    def wrapped(*args, **kwargs):
        with record_function("autoep/moe_layer"):
            return forward(*args, **kwargs)
    return wrapped


def install_ep_backend(engine, name):
    layers = [m for m in engine.module.modules() if isinstance(m, AutoEPMoELayer)]
    if not layers:
        raise RuntimeError("No AutoEPMoELayer found; is expert_parallel enabled in the config?")

    if name != "comm":
        if layers[0].ep_size == 1:
            raise ValueError(f"ep_backend={name} needs ep_size > 1")
        route = importlib.import_module(f"ep_{name}").make_route(layers)
        for layer in layers:
            layer._ep_route = route
            layer.forward = types.MethodType(_routed_forward, layer)

    for layer in layers:
        layer.forward = _with_layer_range(layer.forward)
    print0(f"EP backend: {name} ({len(layers)} MoE layers)")
