"""MoE gate projection must preserve valid rows across padding and compilation."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.moe.block import SparseMoeBlock, route_experts
from src.moe.parallel import MoEParallelConfig

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def make_gate():
    config = SimpleNamespace(hidden_size=2048, num_experts=128,
                             num_experts_per_tok=8, moe_intermediate_size=8,
                             norm_topk_prob=True)
    parallel = MoEParallelConfig(1, 0, 1, 0, False, "triton")
    # Exercise the gate actually wired into SparseMoeBlock, including weight loading.
    gate = SparseMoeBlock(config, parallel).gate.to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(73)
    x = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, 2048, device="cuda", dtype=torch.bfloat16) * .02
    gate.weight_loader(gate.weight, weight)
    return gate, x


@torch.inference_mode()
def test_router_projection_batch_invariance():
    gate, x = make_gate()
    whole = gate(x)
    for bs in [1, 3, 5, 7, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 511]:
        actual = gate(x[:bs])
        torch.testing.assert_close(actual, whole[:bs], atol=0, rtol=0,
                                   msg=lambda msg: f"batch={bs}: {msg}")
        for a, b in zip(route_experts(actual, 8, norm_topk_prob=True),
                        route_experts(whole[:bs], 8, norm_topk_prob=True)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    changed = x.clone()
    changed[7:].normal_()
    torch.testing.assert_close(gate(changed)[:7], whole[:7], atol=0, rtol=0)
    order = torch.randperm(512, device="cuda")
    torch.testing.assert_close(gate(x[order]), whole[order], atol=0, rtol=0)


@torch.inference_mode()
def test_router_projection_accuracy():
    gate, x = make_gate()
    actual = gate(x[:33])
    reference = F.linear(x[:33].double(), gate.weight.double())
    # BF16 output rounds once after FP32 dot accumulation. Check against FP64,
    # not against a shape-dependent BF16 cuBLAS result.
    torch.testing.assert_close(actual.double(), reference, atol=2e-5, rtol=.004)


@torch.inference_mode()
def test_router_projection_compile_and_graph_replay():
    gate, x = make_gate()
    def route(hidden):
        logits = gate(hidden)
        weights, ids = route_experts(logits, 8, norm_topk_prob=True)
        return logits, weights, ids
    compiled = torch.compile(route, fullgraph=True, dynamic=False,
                             mode="max-autotune-no-cudagraphs")
    for bs in [5, 16, 512]:
        for repeat in range(2):
            current = x[:bs] * (1 if repeat == 0 else -1)
            for a, b in zip(compiled(current), route(current)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    static = x[:16].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            route(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = route(static)
    for bs in [5, 7, 9, 15]:
        static.copy_(-x[:16])
        graph.replay()
        for a, b in zip(captured, route(-x[:bs])):
            torch.testing.assert_close(a[:bs], b, atol=0, rtol=0)


@torch.inference_mode()
def test_router_projection_empty_strided_and_fallback_inputs():
    from src.moe.block import RouterLinear

    gate, x = make_gate()
    assert gate(x[:0]).shape == (0, 128)
    torch.testing.assert_close(gate(x[::2]), gate(x)[::2], atol=0, rtol=0)
    # Column-strided input deliberately takes the original linear fallback.
    storage = torch.empty(5, 4096, device="cuda", dtype=torch.bfloat16)
    storage[:, ::2] = x[:5]
    noncontiguous = storage[:, ::2]
    torch.testing.assert_close(gate(noncontiguous), F.linear(noncontiguous, gate.weight), atol=0, rtol=0)
    fallback = RouterLinear(32, 8, bias=True).to(device="cuda", dtype=torch.float32)
    fallback.weight.normal_()
    fallback.bias.normal_()
    data = torch.randn(5, 32, device="cuda")
    torch.testing.assert_close(fallback(data), F.linear(data, fallback.weight, fallback.bias), atol=0, rtol=0)
