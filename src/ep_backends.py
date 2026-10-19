"""Swap the token exchange inside AutoEP's MoE layers for an external library.

"comm" keeps AutoEP's own all-to-all path. Any other name loads src/ep_<name>.py, whose
make_route(layers) returns route(layer, x, ro) -> [T, H]. The route replaces only
dispatch -> experts -> combine: AutoEP's router, grouped-GEMM experts and shared-expert
tail stay, so profiles of different backends differ only in how tokens move.
"""

import importlib
import os
import types

import torch
from torch.profiler import record_function
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer, RouterOutput

from utils import print0

# EP_CHECK=1: on each layer's first call, also run AutoEP's own path on the same input and
# report the relative error, so backends are checked layer by layer rather than end to end.
CHECK = os.environ.get("EP_CHECK", "0") == "1"
_check_errors = []


def _routed_forward(self, hidden_states):
    """AutoEP's forward with the exchange handed to self._ep_route (mirrors its DeepEP branch)."""
    bsz, seqlen, hdim = hidden_states.shape
    x = hidden_states.reshape(-1, hdim)

    with record_function("autoep/router"):
        ro = RouterOutput(*self.router(x, self.expert_bias))

    with torch.no_grad():
        self.tokens_per_expert.add_(ro.num_tokens_per_expert)

    output = self._ep_route(self, x, ro).reshape(bsz, seqlen, hdim)
    output = self._finalize_output(output, x, hidden_states, hdim)
    if CHECK and not getattr(self, "_ep_checked", False):
        _check_against_autoep(self, hidden_states, output)
    return output


def _check_against_autoep(layer, hidden_states, output):
    layer._ep_checked = True
    reference = layer._autoep_forward(hidden_states)
    out, ref = output.float(), reference.float()
    _check_errors.append(((out - ref).norm() / ref.norm()).item())
    if len(_check_errors) == layer._ep_num_layers:
        print0(f"EP_CHECK vs AutoEP comm, relative L2 error per layer: max {max(_check_errors):.2e} "
               f"mean {sum(_check_errors) / len(_check_errors):.2e} over {len(_check_errors)} layers")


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
            layer._autoep_forward = layer.forward
            layer._ep_num_layers = len(layers)
            layer.forward = types.MethodType(_routed_forward, layer)

    for layer in layers:
        layer.forward = _with_layer_range(layer.forward)
    print0(f"EP backend: {name} ({len(layers)} MoE layers)")
