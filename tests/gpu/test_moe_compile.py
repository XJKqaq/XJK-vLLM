"""CUDA MoE helpers must stay in one graph and read updated inputs."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.moe.kernels import cuda

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.fixture(autouse=True)
def reset_compile_state():
    torch._dynamo.reset()
    cuda.clear_state()
    if not cuda.cuda_available():
        pytest.skip("MoE CUDA extension unavailable")
    yield
    torch._dynamo.reset()
    cuda.clear_state()


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize("operation", ["silu", "sum", "align"])
def test_auxiliary_kernel_fullgraph(operation, backend):
    # fullgraph rejects the old direct pybind calls (and tracing the JIT loader).
    if operation == "silu":
        fn = cuda.silu_and_mul
        x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    elif operation == "sum":
        fn = lambda x: cuda.moe_sum(x, 16, 4)
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    else:
        fn = lambda x: cuda.moe_align_block_size(x, 16, 8)
        x = torch.randint(0, 8, (32, 4), device="cuda")
    fn(x)  # Match engine initialization: extension and workspaces are warm.
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
    for repeat in range(3):
        if operation == "align":
            x.fill_(repeat + 1)
            sorted_ids, expert_ids, num_post = compiled(x)
            assert num_post.item() == 128
            assert torch.equal(sorted_ids[:128].sort().values, torch.arange(128, device="cuda", dtype=torch.int32))
            assert torch.equal(expert_ids[:8], torch.full((8,), repeat + 1, device="cuda", dtype=torch.int32))
        else:
            x.normal_()
            actual = compiled(x)
            if operation == "silu":
                up, gate = x.float().chunk(2, -1)
                expected = (up * F.silu(gate)).to(x.dtype)
            else:
                expected = x.view(16, 4, 64).float().sum(1).to(x.dtype)
            torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.01)


def test_fused_moe_fullgraph_repeated_layers():
    from src.moe import clear_fused_state, route_experts
    from src.moe.kernels.triton import forward

    # Reusing pooled buffers across layers must preserve ordering and mutation.
    clear_fused_state()
    torch.manual_seed(73)
    device, dtype = "cuda", torch.bfloat16
    x = torch.randn(16, 64, device=device, dtype=dtype) * 0.1
    router = torch.randn(128, 64, device=device, dtype=dtype) * 0.1
    w13 = torch.randn(128, 128, 64, device=device, dtype=dtype) * 0.1
    w2 = torch.randn(128, 64, 64, device=device, dtype=dtype) * 0.1

    def stack(x, router, w13, w2):
        for _ in range(12):
            weights, ids = route_experts(F.linear(x, router), 8, norm_topk_prob=True)
            y = forward(hidden_states=x, topk_ids=ids, topk_weights=weights,
                        w13_weight=w13, w2_weight=w2)
            x = x + y
        return x

    with torch.inference_mode():
        stack(x, router, w13, w2)
        compiled = torch.compile(stack, fullgraph=True, dynamic=False)
        for _ in range(3):
            x.normal_(0, 0.1)
            expected = stack(x, router, w13, w2).clone()
            actual = compiled(x, router, w13, w2)
            torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.02)
    clear_fused_state()


@pytest.mark.parametrize("operation", ["silu", "sum", "align", "gemm"])
def test_cold_workspace_does_not_recompile_same_shape(operation):
    from src.moe import clear_fused_state
    from src.moe.kernels.triton import forward

    clear_fused_state()
    if operation == "silu":
        fn = cuda.silu_and_mul
        x = torch.randn(19, 128, device="cuda", dtype=torch.bfloat16)
    elif operation == "sum":
        fn = lambda x: cuda.moe_sum(x, 19, 2)
        x = torch.randn(38, 64, device="cuda", dtype=torch.bfloat16)
    elif operation == "align":
        fn = lambda x: cuda.moe_align_block_size(x, 16, 8)
        x = torch.randint(0, 8, (19, 2), device="cuda")
    else:
        x = torch.randn(19, 64, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 8, (19, 2), device="cuda")
        weights = torch.full((19, 2), 0.5, device="cuda", dtype=x.dtype)
        w13 = torch.randn(8, 128, 64, device="cuda", dtype=x.dtype) * .1
        w2 = torch.randn(8, 64, 64, device="cuda", dtype=x.dtype) * .1
        fn = lambda x: forward(hidden_states=x, topk_ids=ids, topk_weights=weights,
                               w13_weight=w13, w2_weight=w2)
    graphs = []

    def count_graphs(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(fn, backend=count_graphs, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        for _ in range(3):
            compiled(x)
    assert len(graphs) == 1, "Creating pooled workspaces must not invalidate a compiled graph"
    clear_fused_state()
