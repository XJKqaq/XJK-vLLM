"""Default Qwen3 CUDA routing, including ties and CUDA Graph replay."""
from __future__ import annotations

import pytest
import torch

from src.moe import route_experts

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_equal_logits_choose_lower_experts(dtype):
    # Losing the fused path would restore torch.topk's different tie ordering.
    x = torch.zeros(4, 128, device="cuda", dtype=dtype)
    weights, ids = route_experts(x, 8, norm_topk_prob=True)
    assert torch.equal(ids, torch.arange(8, device="cuda").expand(4, -1))
    assert torch.equal(weights, torch.full((4, 8), 0.125, device="cuda", dtype=dtype))


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_route_matches_reference_by_expert(normalize, dtype):
    torch.manual_seed(31)
    x = torch.randn(512, 128, device="cuda", dtype=dtype) * 3
    weights, ids = route_experts(x, 8, norm_topk_prob=normalize)
    probs = x.float().softmax(-1)
    chosen = probs.gather(1, ids)
    assert torch.equal(chosen.sort(-1, descending=True).values, probs.topk(8).values)
    expected = chosen / chosen.sum(-1, keepdim=True) if normalize else chosen
    atol, rtol = (0.002, 0.01) if dtype == torch.bfloat16 else (1e-6, 1e-5)
    torch.testing.assert_close(weights, expected.to(dtype), atol=atol, rtol=rtol)
    assert ids.dtype == torch.int64 and weights.dtype == dtype


def test_graph_replay_reads_updated_logits():
    x = torch.zeros(4, 128, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            route_experts(x, 8, norm_topk_prob=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        weights, ids = route_experts(x, 8, norm_topk_prob=True)
    x.copy_(torch.arange(128, device="cuda").expand(4, -1))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(ids, torch.tensor([127, 126, 125, 124, 123, 122, 121, 120], device="cuda").expand(4, -1))
    torch.testing.assert_close(weights.float().sum(-1), torch.ones(4, device="cuda"), atol=.005, rtol=0)


def test_empty_cuda_input():
    weights, ids = route_experts(torch.empty(0, 128, device="cuda", dtype=torch.bfloat16), 8, norm_topk_prob=True)
    assert weights.shape == ids.shape == (0, 8)
    assert ids.dtype == torch.int64


def test_noncontiguous_logits_keep_reference_behavior():
    x = torch.arange(1024, device="cuda", dtype=torch.float32).view(128, 8).T
    assert x.stride(1) != 1
    weights, ids = route_experts(x, 8, norm_topk_prob=True)
    ref_weights, ref_ids = x.softmax(-1).topk(8)
    ref_weights /= ref_weights.sum(-1, keepdim=True)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights)
