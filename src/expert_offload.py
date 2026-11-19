"""Run a rank's tokens through experts kept in host RAM, fetched to the GPU as needed.

The alternative to expert parallelism explored here: every rank holds every expert
of the layer in pinned host memory and only some of them on its GPU (the resident
set). No token leaves its rank. An expert a token needs that is not resident is
copied from RAM over PCIe instead of the token being sent to another rank.

Three things keep the copies off the critical path:
    Resident set: experts that stay on the GPU, e.g. the most popular ones.
    Prefetch: prefetch(expert_ids) starts copying experts before the layer's routing
        is known, from a prediction. The copies run on their own stream, under
        whatever the GPU computes meanwhile.
    Pipelining: once the routing is known, forward() starts copying the experts
        that are still missing, in `degree` groups, and runs the experts group by
        group: first the rows of experts already on the GPU, then each group's rows
        as soon as its copies land. Expert compute overlaps the remaining copies.

After a forward, the fetched experts stay until release() drops everything but the
resident set, so a caller chooses whether fetched experts are reused.

Forward only. One host sync per forward, to read which experts are needed.

Usage:
    from spec_ep.expert_offload import OffloadedExperts
    experts = OffloadedExperts(w1, w2, w3, device, resident=hot_ids)
    experts.set_resident(other_ids)                 # optional, a new resident set
    experts.prefetch(predicted_ids)                 # optional, before the layer
    output = experts.forward(tokens, weights, route, degree=2)
    experts.release()                               # drop what was fetched
"""
import torch
from torch.profiler import record_function

from deepspeed.moe.ep_experts import GroupedExperts
from spec_ep.rbd import _gather_sum

__all__ = ["OffloadedExperts"]


def _runs(ids: list[int]) -> list[tuple[int, int]]:
    """Merge sorted ids into [start, end) runs, so neighbors share one copy.

    Returns:
        runs: The runs, in order.
    """
    runs = []
    for e in ids:
        if runs and runs[-1][1] == e:
            runs[-1] = (runs[-1][0], e + 1)
        else:
            runs.append((e, e + 1))
    return runs


class OffloadedExperts:
    """All E experts of one layer in pinned host memory, some of them on the GPU.

    The GPU side has room for all E experts and expert e always lands in slot e, so
    fetching never has to pick a victim; which slots count as loaded is bookkeeping.
    A real deployment would cap the slots, which changes the memory used but not the
    cost of a fetch or of a forward.

    Attributes:
        num_experts: E.
        fetched: Experts copied from host memory so far, prefetches included.
    """

    def __init__(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
        device: torch.device,
        resident: list[int] | None = None,
    ) -> None:
        """Pin the weights in host memory and load the resident experts.

        Args:
            w1: [E, hidden, H] gate projection of every expert, on the CPU.
            w2: [E, H, hidden] down projection.
            w3: [E, hidden, H] up projection.
            device: This rank's GPU.
            resident: Experts that are always on the GPU. None means none.
        """
        self.num_experts = w1.shape[0]
        self.device = device
        self._host = [w.pin_memory() for w in (w1, w2, w3)]
        self._experts = GroupedExperts(w1.shape[2], w1.shape[1], self.num_experts).to(
            device=device, dtype=w1.dtype)
        self._gpu = [self._experts.w1.data, self._experts.w2.data, self._experts.w3.data]
        self._copy_stream = torch.cuda.Stream(device)
        # Expert -> event its copy completes at; None once it is known to have landed.
        self._loaded: dict[int, torch.cuda.Event | None] = {}
        self._last_use: torch.cuda.Event | None = None
        self.fetched = 0
        self.set_resident(resident or [])

    def set_resident(self, resident: list[int]) -> None:
        """Replace the resident set, load it, and forget every other expert.

        Blocks until the resident experts are on the GPU.

        Args:
            resident: Experts that are always on the GPU from now on.
        """
        self._resident = sorted(resident)
        self._loaded = {}
        event = self._fetch(self._resident)
        if event is not None:
            event.synchronize()
        self.fetched = 0
        self.release()

    def _fetch(self, ids: list[int]) -> torch.cuda.Event | None:
        """Start copying experts from host memory, without waiting.

        Args:
            ids: Sorted experts to copy, none of them loaded.

        Returns:
            event: Completes when all of them are on the GPU. None if ids is empty.
        """
        if not ids:
            return None
        with torch.cuda.stream(self._copy_stream):
            # A slot may still be read by the previous forward's experts.
            if self._last_use is not None:
                self._copy_stream.wait_event(self._last_use)
            for a, b in _runs(ids):
                for gpu, host in zip(self._gpu, self._host):
                    gpu[a:b].copy_(host[a:b], non_blocking=True)
            event = self._copy_stream.record_event()
        self._loaded.update(dict.fromkeys(ids, event))
        self.fetched += len(ids)
        return event

    def prefetch(self, expert_ids: list[int]) -> None:
        """Start copying experts a coming forward is predicted to need.

        Returns at once; the copies run on their own stream. Experts already loaded
        or on their way are skipped.

        Args:
            expert_ids: Predicted experts.
        """
        with record_function("offload/prefetch"):
            self._fetch(sorted(set(expert_ids) - self._loaded.keys()))

    def wait(self) -> None:
        """Block until every copy issued so far has landed."""
        self._copy_stream.synchronize()
        self._loaded = dict.fromkeys(self._loaded)

    def release(self) -> None:
        """Forget every fetched expert, keeping only the resident set.

        Their slots keep their bytes, but a later forward copies them again.
        """
        self._loaded = dict.fromkeys(self._resident)

    def forward(
        self,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        route: torch.Tensor,
        degree: int = 1,
    ) -> torch.Tensor:
        """Run every token through its experts on this rank and combine the outputs.

        Experts that are neither loaded nor on their way are fetched in `degree`
        groups of about equal row count, busiest experts first. The rows of loaded
        experts run first, then the rows waiting for each earlier prefetch, then
        each group's.

        Args:
            tokens: [num_tokens, H] tokens on this rank.
            weights: [num_tokens, k] combine weights, where weights[t, j] scales the
                output of expert route[t, j] for token t.
            route: [num_tokens, k] experts each token is routed to.
            degree: Groups to fetch the missing experts in. With 0 nothing is
                pipelined: every copy lands first, then all rows run at once.

        Returns:
            output: [num_tokens, H] weighted sum of each token's expert outputs, in
                input order.
        """
        E, device = self.num_experts, self.device
        num_tokens, k = route.shape
        flat = route.flatten().long()

        with record_function("offload/plan"):
            counts = torch.zeros(E, dtype=torch.int32, device=device)
            counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
            rows_of = counts.tolist()  # the one host sync
            needed = [e for e in range(E) if rows_of[e] > 0]
            missing = sorted((e for e in needed if e not in self._loaded),
                             key=lambda e: -rows_of[e])

            # Each stage is (event its experts are on the GPU by, experts).
            stages: list[tuple[torch.cuda.Event | None, list[int]]]
            if degree == 0:
                self._fetch(sorted(missing))
                # The copy stream runs in order, so this covers every earlier copy.
                stages = [(self._copy_stream.record_event(), needed)]
            else:
                # Stage 0 holds the experts that are on the GPU, then one stage per
                # prefetch still in flight, then one per group of missing experts.
                on_gpu, waiting = [], {}
                for e in needed:
                    if e not in self._loaded:
                        continue
                    event = self._loaded[e]
                    if event is None or event.query():
                        on_gpu.append(e)
                    else:
                        waiting.setdefault(event, []).append(e)
                stages = [(None, on_gpu), *waiting.items()]
                target = sum(rows_of[e] for e in missing) / degree
                group, group_rows = [], 0
                for i, e in enumerate(missing):
                    group.append(e)
                    group_rows += rows_of[e]
                    if group_rows >= target or i == len(missing) - 1:
                        stages.append((self._fetch(sorted(group)), sorted(group)))
                        group, group_rows = [], 0

            # Sort the rows by stage, then expert, which is the order each stage's
            # grouped GEMM wants. One small transfer tells the GPU every stage.
            stage_of = torch.full((E,), len(stages), dtype=torch.long)
            for s, (_, ids) in enumerate(stages):
                stage_of[ids] = s
            stage_of = stage_of.to(device)
            order = (stage_of[flat] * E + flat).argsort(stable=True)
            inputs = tokens[order // k]
            in_stage = stage_of.unsqueeze(0) == torch.arange(len(stages), device=device).unsqueeze(1)
            stage_counts = counts.unsqueeze(0) * in_stage

        outputs, start = [], 0
        stream = torch.cuda.current_stream(device)
        for s, (event, ids) in enumerate(stages):
            rows = sum(rows_of[e] for e in ids)
            if rows == 0:
                continue
            with record_function("offload/experts"):
                if event is not None:
                    stream.wait_event(event)
                outputs.append(self._experts(inputs[start:start + rows], stage_counts[s]))
            start += rows
        self._last_use = stream.record_event()

        with record_function("offload/merge"):
            position = torch.empty_like(order)
            position[order] = torch.arange(order.numel(), device=device)
            return _gather_sum(torch.cat(outputs), position.view(num_tokens, k), weights)
