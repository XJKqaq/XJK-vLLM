"""Fused FP32 softmax, Top-K and optional selected-weight normalization."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _route_kernel(X, W, IDS, E: tl.constexpr, K: tl.constexpr,
                  STRIDE: tl.constexpr, BLOCK: tl.constexpr,
                  KK: tl.constexpr, NORMALIZE: tl.constexpr):
    # logits [N,E]；每个 program 产生一行权重和全局专家号 [K]。
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * STRIDE + cols, cols < E, other=-float("inf")).to(tl.float32)
    p = tl.exp(x - tl.max(x, 0))
    p = p / tl.sum(p, 0)
    slots = tl.arange(0, KK)
    selected = tl.full((KK,), 0.0, tl.float32)
    indices = tl.full((KK,), 0, tl.int32)
    for j in tl.static_range(K):
        value = tl.max(p, 0)
        # 并列时选择较小专家号；次序可能与 torch.topk 不同。
        index = tl.min(tl.where((p == value) & (cols < E), cols, 2147483647), 0)
        selected = tl.where(slots == j, value, selected)
        indices = tl.where(slots == j, index, indices)
        p = tl.where(cols == index, -float("inf"), p)
    if NORMALIZE:
        selected = selected / tl.sum(selected, 0)
    tl.store(W + row * K + slots, selected, slots < K)
    tl.store(IDS + row * K + slots, indices, slots < K)


def fused_route(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA logits with a contiguous expert dimension; dispatch guards live in block.py."""
    n, e = router_logits.shape
    weights = torch.empty((n, top_k), device=router_logits.device, dtype=router_logits.dtype)
    ids = torch.empty((n, top_k), device=router_logits.device, dtype=torch.int64)
    if n:
        _route_kernel[(n,)](router_logits, weights, ids, e, top_k,
                           router_logits.stride(0), triton.next_power_of_2(e),
                           triton.next_power_of_2(top_k), norm_topk_prob,
                           num_warps=1)
    return weights, ids
