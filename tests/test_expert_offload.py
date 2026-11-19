"""Tests for experts offloaded to host RAM (spec_ep.expert_offload).

Runs on one GPU. Every expert has its own random weights, so a row run through the
wrong expert, or through an expert whose weights haven't landed, changes the output.
The reference runs each token's experts one by one from the host weights. DeepSpeed's
Triton grouped GEMM differs from it by about 3e-3 of the largest output even in
float32, so outputs are compared to 2e-2 of the largest output; a misrouted row
changes them by about 1.

Usage:
    python -m pytest tests/test_expert_offload.py -v
"""
import pytest
import torch
import torch.nn.functional as F

from spec_ep.expert_offload import OffloadedExperts, _runs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

E, H, HIDDEN, TOP_K, NUM_TOKENS = 16, 32, 8, 4, 64


def _make(seed: int = 0) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make expert weights and one batch of routed tokens.

    Returns:
        host: w1 [E, HIDDEN, H], w2 [E, H, HIDDEN] and w3 [E, HIDDEN, H], on the CPU.
        tokens: [NUM_TOKENS, H] on the GPU.
        weights: [NUM_TOKENS, TOP_K] combine weights on the GPU.
        route: [NUM_TOKENS, TOP_K] expert ids on the GPU. Experts 12 to 15 get no rows.
    """
    gen = torch.Generator().manual_seed(seed)
    host = [torch.randn(E, HIDDEN, H, generator=gen), torch.randn(E, H, HIDDEN, generator=gen),
            torch.randn(E, HIDDEN, H, generator=gen)]
    tokens = torch.randn(NUM_TOKENS, H, generator=gen).cuda()
    weights = torch.rand(NUM_TOKENS, TOP_K, generator=gen).cuda()
    route = torch.rand(NUM_TOKENS, E - 4, generator=gen).topk(TOP_K, dim=-1).indices.cuda()
    return host, tokens, weights, route


def _reference(
    host: list[torch.Tensor],
    tokens: torch.Tensor,
    weights: torch.Tensor,
    route: torch.Tensor,
) -> torch.Tensor:
    """Run every (token, expert) pair on its own and sum each token's weighted outputs.

    Returns:
        output: [NUM_TOKENS, H].
    """
    w1, w2, w3 = (w.cuda() for w in host)
    output = torch.zeros_like(tokens)
    for j in range(route.shape[1]):
        e = route[:, j]
        hidden = F.silu(torch.einsum("th,tdh->td", tokens, w1[e])) * torch.einsum(
            "th,tdh->td", tokens, w3[e])
        output += weights[:, j:j + 1] * torch.einsum("td,thd->th", hidden, w2[e])
    return output


def _assert_close(output: torch.Tensor, expected: torch.Tensor) -> None:
    error = ((output - expected).abs().max() / expected.abs().max()).item()
    assert error < 2e-2, f"relative error {error:.1e}"


def test_runs_merge_neighbors() -> None:
    assert _runs([0, 1, 2, 5, 7, 8]) == [(0, 3), (5, 6), (7, 9)]
    assert _runs([]) == []


@pytest.mark.parametrize("degree", [0, 1, 3])
@pytest.mark.parametrize("resident", [[], [0, 1, 5], list(range(E))])
def test_forward_matches_reference(degree: int, resident: list[int]) -> None:
    host, tokens, weights, route = _make()
    experts = OffloadedExperts(*host, torch.device("cuda"), resident=resident)
    expected = _reference(host, tokens, weights, route)
    for _ in range(2):  # the second call starts from a released cache
        output = experts.forward(tokens, weights, route, degree=degree)
        _assert_close(output, expected)
        experts.release()


def test_fetches_only_what_is_missing() -> None:
    host, tokens, weights, route = _make()
    needed = set(route.flatten().tolist())
    experts = OffloadedExperts(*host, torch.device("cuda"), resident=[0, 1])
    experts.forward(tokens, weights, route, degree=2)
    assert experts.fetched == len(needed - {0, 1})
    # Fetched experts stay until released.
    experts.forward(tokens, weights, route, degree=2)
    assert experts.fetched == len(needed - {0, 1})
    experts.release()
    experts.forward(tokens, weights, route, degree=2)
    assert experts.fetched == 2 * len(needed - {0, 1})


def test_prefetch_is_used_and_not_repeated() -> None:
    host, tokens, weights, route = _make()
    needed = sorted(set(route.flatten().tolist()))
    predicted = needed[::2] + [E - 1]  # half of what is needed, and one expert that isn't
    experts = OffloadedExperts(*host, torch.device("cuda"))
    experts.prefetch(predicted)
    experts.prefetch(predicted)
    assert experts.fetched == len(predicted)
    output = experts.forward(tokens, weights, route, degree=2)
    _assert_close(output, _reference(host, tokens, weights, route))
    assert experts.fetched == len(set(needed) | {E - 1})


def test_set_resident_replaces_the_resident_set() -> None:
    host, tokens, weights, route = _make()
    needed = set(route.flatten().tolist())
    experts = OffloadedExperts(*host, torch.device("cuda"), resident=[0])
    experts.set_resident(sorted(needed))
    experts.forward(tokens, weights, route)
    assert experts.fetched == 0
