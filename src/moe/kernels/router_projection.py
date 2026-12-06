"""Fixed-order Qwen3 BF16 router projection, shared by eager and compiled calls."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, Y, M, SX: tl.constexpr, SW: tl.constexpr,
             H: tl.constexpr, E: tl.constexpr):
    # Never tune tile dimensions or split-K based on M. Every valid row uses
    # the same FP32 accumulation order, including partial/padded row tiles.
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    experts = tl.program_id(1) * 32 + tl.arange(0, 32)
    offsets = tl.arange(0, 128)
    acc = tl.zeros((16, 32), tl.float32)
    for start in range(tl.cdiv(H, 128)):
        k = start * 128 + offsets
        x = tl.load(X + rows[:, None] * SX + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < H), other=0)
        w = tl.load(W + experts[None, :] * SW + k[:, None],
                    (experts[None, :] < E) & (k[:, None] < H), other=0)
        acc = tl.dot(x, w, acc)
    tl.store(Y + rows[:, None] * E + experts[None, :], acc,
             (rows[:, None] < M) & (experts[None, :] < E))


@torch.library.custom_op("vllm::router_projection", mutates_args=())
def router_projection(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Inference-only [N,2048] @ [128,2048].T; output rounds once to BF16."""
    assert hidden.is_cuda and weight.is_cuda and hidden.device == weight.device
    assert hidden.dtype == weight.dtype == torch.bfloat16
    assert hidden.ndim == 2 and weight.shape == (128, 2048) and hidden.shape[1] == 2048
    assert hidden.stride(1) == weight.stride(1) == 1
    out = torch.empty((hidden.shape[0], 128), device=hidden.device, dtype=hidden.dtype)
    if hidden.shape[0]:
        _project[(triton.cdiv(hidden.shape[0], 16), 4)](
            hidden, weight, out, hidden.shape[0], hidden.stride(0), weight.stride(0),
            2048, 128, num_warps=4, num_stages=2,
        )
    return out


@router_projection.register_fake
def _projection_fake(hidden, weight):
    return hidden.new_empty((hidden.shape[0], weight.shape[0]))
