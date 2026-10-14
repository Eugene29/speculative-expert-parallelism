"""Record which experts every token is routed to, together with two training-free predictions.

For MoE layer L the router is ``gate_L`` applied to ``x_L = post_attention_layernorm_L(h_L + attn_L)``.
The predictors apply the same ``gate_L`` to an activation that is available earlier:

    prev   x_{L-1}, the MoE input of the previous layer. Known one whole layer ahead, so an
           expert fetch can overlap with MoE L-1 and attention L.
    pre    post_attention_layernorm_L(h_L), the input of layer L before its attention. Known one
           attention ahead, so a fetch can overlap with attention L only.

Routers are replicated on every EP rank, so this works unchanged for any ep_size.
"""

import numpy as np
import torch


class RoutingRecorder:
    """Forward hooks that accumulate true and predicted expert ids on CPU.

    ``decoder_layers[i].mlp`` must be ``ep_layers[i]``. ``top_p`` is how many predicted experts
    are kept per token, ranked best first, so recall at any budget up to ``top_p`` can be derived
    offline. ``hidden_layers`` additionally keeps the ``pre`` activation of those layers, as
    training data for a learned predictor.
    """

    def __init__(self, decoder_layers, ep_layers, top_p: int = 64, hidden_layers=()):
        self.num_layers = len(ep_layers)
        self.top_p = top_p
        self.hidden_layers = set(hidden_layers)
        self.enabled = False
        self._handles = []
        self.reset()
        gates = [layer.router.gate for layer in ep_layers]

        for i, (decoder_layer, ep_layer) in enumerate(zip(decoder_layers, ep_layers)):
            assert decoder_layer.mlp is ep_layer
            next_gate = gates[i + 1] if i + 1 < self.num_layers else None
            self._handles.append(ep_layer.router.register_forward_hook(self._router_hook(i, next_gate)))
            self._handles.append(
                decoder_layer.register_forward_pre_hook(
                    self._layer_pre_hook(i, decoder_layer.post_attention_layernorm, gates[i])))

    def reset(self) -> None:
        self.true = [[] for _ in range(self.num_layers)]
        self.pred_prev = [[] for _ in range(self.num_layers)]
        self.pred_pre = [[] for _ in range(self.num_layers)]
        self.hidden = {i: [] for i in self.hidden_layers}
        self.shapes = []  # (B, S) of every forward call, to recover sequence structure

    def _top(self, logits):
        return logits.topk(self.top_p, dim=-1).indices.to(torch.int16).cpu()

    def _router_hook(self, i, next_gate):

        def hook(module, inputs, output):
            if not self.enabled:
                return
            self.true[i].append(output[1].to(torch.int16).cpu())  # selected_experts [T, K]
            if next_gate is not None:
                self.pred_prev[i + 1].append(self._top(next_gate(inputs[0])))

        return hook

    def _layer_pre_hook(self, i, norm, gate):

        def hook(module, args):
            if not self.enabled:
                return
            hidden = args[0]  # [B, S, H]
            if i == 0:
                self.shapes.append(tuple(hidden.shape[:2]))
            x = norm(hidden).reshape(-1, hidden.shape[-1])
            self.pred_pre[i].append(self._top(gate(x)))
            if i in self.hidden_layers:
                self.hidden[i].append(x.to(torch.float16).cpu())

        return hook

    def save(self, path: str, **metadata) -> None:
        """Write ``true [L, N, K]``, ``pred_prev [L, N, P]`` (layer 0 is all -1) and ``pred_pre [L, N, P]``."""
        true = torch.stack([torch.cat(t) for t in self.true]).numpy()
        pred_pre = torch.stack([torch.cat(t) for t in self.pred_pre]).numpy()
        pred_prev = np.full_like(pred_pre, -1)
        for i in range(1, self.num_layers):
            pred_prev[i] = torch.cat(self.pred_prev[i]).numpy()
        hidden = {f"hidden_{i}": torch.cat(h).numpy() for i, h in self.hidden.items()}
        np.savez(path, true=true, pred_prev=pred_prev, pred_pre=pred_pre, shapes=np.array(self.shapes), **hidden,
                 **metadata)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
