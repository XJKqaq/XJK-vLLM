"""MoE kernels: CUDA aux (align/silu/sum) + Triton grouped GEMM."""

# CUDA 辅助算子配合 Triton GEMM；扩展在首次实际调用时尝试 JIT 加载。
from .cuda import (
    align_capacity,
    clear_state as clear_cuda_state,
    cuda_available,
    moe_align_block_size,
    moe_sum,
    silu_and_mul,
)
from . import triton

__all__ = [
    "align_capacity",
    "clear_cuda_state",
    "cuda_available",
    "moe_align_block_size",
    "moe_sum",
    "silu_and_mul",
    "triton",
]
