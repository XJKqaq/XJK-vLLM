"""Fused MoE forward: FlashInfer cutlass (SM89+) or Triton GEMM."""

from __future__ import annotations

# M/K/H=token数/每token专家数/隐藏维度，E/i=本地专家数/中间维度。
# 输入 hidden [M,H]、本地编号/权重 [M,K]、w13 [E,2i,H]、w2 [E,H,i]；输出 [M,H]。
import torch

from .kernels import clear_cuda_state
from .kernels import triton as triton_moe

# 工作区按形状复用；返回值可能共享缓存存储，同 key 的下一次调用会覆盖。
_IDS: dict[tuple, torch.Tensor] = {}
_SCALES: dict[tuple, torch.Tensor] = {}
_OUT: dict[tuple, torch.Tensor] = {}


# 清空融合入口及 Triton/CUDA 辅助算子的张量工作区缓存。
def clear_fused_state() -> None:
    _IDS.clear()
    _SCALES.clear()
    _OUT.clear()
    triton_moe.clear_state()
    clear_cuda_state()


# 按 key 复用工作区；形状、类型或设备不匹配时重新分配。
def _scratch(cache, key, *, shape, dtype, device):
    buf = cache.get(key)
    if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(shape, dtype=dtype, device=device)
        cache[key] = buf
    return buf


# 适配路由编号和权重类型，调用 FlashInfer CUTLASS 计算本地 MoE 输出。
def _cutlass(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    from flashinfer import cutlass_fused_moe
    from flashinfer.tllm_enums import ActivationType

    t, k = hidden_states.shape[0], topk_ids.shape[1]
    h = hidden_states.shape[1]
    dev = hidden_states.device
    di = dev.index or 0
    out = _scratch(
        _OUT, (di, t, h, hidden_states.dtype), shape=(t, h), dtype=hidden_states.dtype, device=dev
    )
    # 适配 CUTLASS：ids int32 [M,K]、scales FP32 [M,K]，out 为模型 dtype [M,H]。
    ids = _scratch(_IDS, (di, t, k), shape=(t, k), dtype=torch.int32, device=dev)
    scales = _scratch(
        _SCALES, (di, t, k), shape=(t, k), dtype=torch.float32, device=dev
    )
    ids.copy_(topk_ids.to(torch.int32))
    scales.copy_(topk_weights.float())
    # EP 已在外层将远端专家映射为 -1；这里仅做本地计算，跨 rank 求和留给 block.py。
    result = cutlass_fused_moe(
        hidden_states,
        ids,
        scales,
        w13_weight,
        w2_weight,
        hidden_states.dtype,
        quant_scales=None,
        output=out,
        ep_size=1,
        ep_rank=0,
        activation_type=ActivationType.Swiglu,
    )
    return result[0] if isinstance(result, (list, tuple)) else result


# 按后端配置分派到 CUTLASS 或 Triton 的融合 MoE 前向。
def fused_moe_forward(
    *,
    backend: str,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
) -> torch.Tensor:
    if backend == "cutlass":
        return _cutlass(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
        )
    if backend == "triton":
        return triton_moe.forward(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
        )
    raise ValueError(f"unknown MoE backend: {backend!r}")
